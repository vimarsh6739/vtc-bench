"""Compare Generative Recommenders' Triton training kernels with VTC."""

import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import distribution, version
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
from urllib.parse import unquote, urlsplit

from compat import NEEDS, ReferencePorts
from registry import OPS

ROOT = Path(__file__).resolve().parents[2]
NAME = "generative-recommenders"


def select(ops, configs):
    names = list(OPS) if "all" in ops else list(dict.fromkeys(ops))
    pairs = []
    for name in names:
        options = OPS[name].configs
        requested = options if "all" in configs else configs or options[:1]
        for config in requested:
            if config not in options:
                raise ValueError(f"{name} supports {', '.join(options)}")
            pairs.append((name, config))
    return list(dict.fromkeys(pairs))


def git(path, *args):
    return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()


def package_build(name):
    """Identify local development installs and wheels without exposing private URLs."""
    source = json.loads(distribution(name).read_text("direct_url.json") or "{}")
    result = {}
    archive = source.get("archive_info", {}).get("hashes", {}).get("sha256")
    if archive:
        result["sha256"] = archive
    vcs = source.get("vcs_info", {})
    if "commit_id" in vcs:
        result["commit"] = vcs["commit_id"]
    if source.get("dir_info", {}).get("editable"):
        result["editable"] = True
        uri = urlsplit(source["url"])
        path = Path(unquote(uri.path))
        if uri.scheme == "file" and (path / ".git").exists():
            result["commit"] = git(path, "rev-parse", "HEAD")
            result["dirty"] = bool(git(path, "--no-optional-locks", "status", "--porcelain"))
    return result


def assembler(ptxas):
    # Triton can use a bundled assembler or an override. Record the binary
    # that this process resolved, independently of the requested path.
    with Path(ptxas.path).open("rb") as binary:
        return dict(version=ptxas.version, sha256=hashlib.file_digest(binary, "sha256").hexdigest())


def worker(arm, request, result):
    checkout = ROOT / f"{NAME}-{arm}"
    if not (checkout / ".git").exists():
        raise RuntimeError(f"Run git submodule update --init -- {NAME}-ref {NAME}-vtc")
    used_ports = []
    if arm == "ref":
        names = {NEEDS[op] for op, _ in request["pairs"] if op in NEEDS}
        if names:
            ports = ReferencePorts(checkout, ROOT / "results" / NAME / "reference-ports", names)
            sys.meta_path.insert(0, ports)
            used_ports = ports.records
            print(f"Reference uses the Triton 3.9 compatibility port for {sorted(names)}", flush=True)
    sys.path.insert(0, str(checkout))
    import generative_recommenders
    import torch
    import triton
    from measurement import evaluate

    if Path(generative_recommenders.__file__).resolve().parent.parent != checkout.resolve():
        raise RuntimeError("Unexpected generative_recommenders import")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(2)
    device = torch.cuda.get_device_properties(0)
    stack = dict(
        packages={
            name: version(name)
            for name in ("torch", "triton", "vtc", "enzyme-ad", "numpy", "gin-config", "einops")
        },
        builds={name: package_build(name) for name in ("triton", "vtc", "enzyme-ad")},
        ptxas=assembler(triton.knobs.nvidia.ptxas),
        python=platform.python_version(),
        torch_commit=torch.version.git_version,
        driver=subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
        ).splitlines()[0]
        if shutil.which("nvidia-smi")
        else None,
        cuda=torch.version.cuda,
        gpu=device.name,
        device=str(device.uuid),
        capability=[device.major, device.minor],
        environment={
            k: os.getenv(k)
            for k in (
                "TRITON_PTXAS_PATH",
                "CUDA_VISIBLE_DEVICES",
                "TRITON_F32_DEFAULT",
                "TRITON_CACHE_AUTOTUNING",
            )
        },
        allow_tf32=torch.backends.cuda.matmul.allow_tf32,
    )
    report = dict(
        arm=arm,
        compatibility_ports=used_ports,
        stack=stack,
        commit=git(checkout, "rev-parse", "HEAD"),
        dirty=bool(git(checkout, "status", "--porcelain")),
        rows=[],
    )
    with torch.cuda.stream(torch.cuda.Stream()):
        for op, config in request["pairs"]:
            print(f"Checking {arm} {op}/{config}", flush=True)
            row = evaluate(
                op,
                config,
                request["dtype"],
                request["seed"],
                arm == "vtc",
                request["mode"],
                request["repetitions"],
                request.get("check_replays", False),
            )
            report["rows"].append(row)
    result.write_text(json.dumps(report, allow_nan=False))


def pair(ref, vtc, request):
    if ref["stack"] != vtc["stack"]:
        raise ValueError("Different software or GPU between arms")
    rows = []
    for a, b, key in zip(ref["rows"], vtc["rows"], request["pairs"], strict=True):
        if (a["op"], a["config"]) != tuple(key):
            raise ValueError("Unexpected row order")
        for field in (
            "op",
            "config",
            "inputs",
            "seeds",
            "active",
            "layout",
            "seed",
            "dtype",
            "contract",
            "single_backward",
        ):
            if a[field] != b[field]:
                raise ValueError(f"{key} mismatch in {field}")
        expected_outputs = a["outputs"].copy()
        if a["contract"] == "forward-only-reference":
            if request["mode"] != "check" or any(k.startswith("d_") for k in expected_outputs):
                raise ValueError("Cannot pair a forward-only reference with a timed derivative")
            for name in a["active"]:
                expected_outputs["d_" + name] = {k: a["layout"][name][k] for k in ("shape", "dtype")}
        if b["outputs"] != expected_outputs:
            raise ValueError(f"{key} mismatch in outputs")
        if a.get("dispatch") != b.get("dispatch"):
            raise ValueError(f"{key} dispatch mismatch")
        if request.get("check_replays") and a["contract"] != "forward-only-reference":
            expected = {
                "backward": {"backend": "cuda-graph", "count": 3},
                "step": {"backend": "eager" if key[0] == "helion-split" else "cuda-graph", "count": 3},
            }
            if a.get("replays") != expected or b.get("replays") != expected:
                raise ValueError(f"{key} incomplete or inconsistent replay checks")
        ratios = {}
        passed = not (a.get("validation_failures") or b.get("validation_failures"))
        if request["mode"] != "check":
            if not passed:
                raise ValueError(f"Cannot time {key} after a failed numerical comparison")
            if a.get("timer") != b.get("timer") or a["median_us"].keys() != b["median_us"].keys():
                raise ValueError(f"{key} timing scopes differ")
            for scope in a["median_us"]:
                ratios[scope] = b["median_us"][scope] / a["median_us"][scope]
        rows.append(
            dict(op=key[0], config=key[1], contract=a["contract"], passed=passed, vtc_over_handwritten=ratios)
        )
    return rows


def main():
    if sys.argv[1:2] == ["--worker"]:
        worker(sys.argv[2], json.loads(sys.argv[3]), Path(sys.argv[4]))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--op", action="append", choices=[*OPS, "all"], help="repeat for a subset")
    parser.add_argument("--config", action="append", default=[], help="variant name or all")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="float32")
    parser.add_argument(
        "--mode",
        choices=["backward", "step"],
        default="backward",
        help="time derivative kernels alone or with forward kernels, excluding caller setup in both modes",
    )
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument(
        "--check-replays",
        action="store_true",
        help="also verify backward and step replays for each pair, implies --check-only",
    )
    parser.add_argument("--repetitions", type=int, default=17)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.list:
        for op, spec in OPS.items():
            kind = "single" if spec.single else "multi" if spec.paired else "check"
            print(
                f"{op:26} {kind:6} {spec.contract} {spec.source}:{spec.primal}  [{', '.join(spec.configs)}]"
            )
        return
    if args.repetitions < 1:
        parser.error("--repetitions must be positive")
    try:
        pairs = select(args.op or ["jagged-reverse"], args.config)
    except ValueError as exc:
        parser.error(str(exc))
    mode = "check" if args.check_only or args.check_replays else args.mode
    if mode != "check":
        unpaired = {op for op, _ in pairs if not OPS[op].paired}
        if unpaired:
            message = f"{', '.join(sorted(unpaired))} has no handwritten backward. Use --check-only."
            if "all" not in args.op:
                parser.error(message)
            print(f"Skipping unpaired operators. {message}", file=sys.stderr)
            pairs = [(op, config) for op, config in pairs if op not in unpaired]
    request = dict(pairs=pairs, dtype=args.dtype, seed=args.seed, mode=mode, repetitions=args.repetitions)
    if args.check_replays:
        request["check_replays"] = True
    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        for arm in ("ref", "vtc"):
            output = Path(tmp) / (arm + ".json")
            subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--worker",
                    arm,
                    json.dumps(request),
                    str(output),
                ],
                cwd=ROOT,
                check=True,
            )
            results[arm] = json.loads(output.read_text())
    rows = pair(**results, request=request)
    report = dict(
        schema=1,
        timestamp=datetime.now(timezone.utc).isoformat(),
        benchmark_commit=git(ROOT, "rev-parse", "HEAD"),
        submodule_pins={arm: git(ROOT, "rev-parse", f"HEAD:{NAME}-{arm}") for arm in ("ref", "vtc")},
        benchmark_dirty=bool(
            git(
                ROOT,
                "status",
                "--porcelain",
                "--",
                f"benchmarks/{NAME}",
                "run-benchmark.py",
                ".gitmodules",
                "requirements.txt",
                f"{NAME}-ref",
                f"{NAME}-vtc",
            )
        ),
        request=request,
        comparisons=rows,
        passed=all(row["passed"] for row in rows),
        **results,
    )
    path = (
        args.output or ROOT / "results" / NAME / f"{pairs[0][0] if len(pairs) == 1 else 'suite'}-{mode}.json"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for row, a, b in zip(rows, results["ref"]["rows"], results["vtc"]["rows"], strict=True):
        status = "PASS" if row["passed"] else "FAIL"
        print(f"{status} {row['op']}/{row['config']} {args.dtype} {mode} {row['contract']}")
        if not row["passed"]:
            for label, arm in (("ref", a), ("vtc", b)):
                failed = arm["validation_failures"]
                if not failed:
                    print(f"  {label} passed")
                for error in failed:
                    codes = f" codes={error['code_mismatches']}" if "code_mismatches" in error else ""
                    print(
                        f"  {label} {error['stage']} {error['output']} vs FP64 "
                        f"L2={error['l2']:.5g} Linf={error['linf']:.5g} limits={error['limits']}{codes}"
                    )
        for scope, ratio in row["vtc_over_handwritten"].items():
            print(
                f"  {scope} handwritten {a['median_us'][scope]:.3f} us, "
                f"VTC {b['median_us'][scope]:.3f} us, VTC / handwritten {ratio:.3f}"
            )
    print(path)
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
