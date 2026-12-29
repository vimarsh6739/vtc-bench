"""Compare NeMo reverse kernels in isolated CUDA processes."""

import argparse
import hashlib
import json
import multiprocessing
import os
import platform
import subprocess
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from importlib.metadata import distribution, version
from importlib.util import find_spec
from pathlib import Path
from statistics import median
from types import ModuleType

from cases import CONFIGS, DIAGNOSTICS, make_case

ROOT = Path(__file__).resolve().parents[2]


def select_checkout(checkout):
    """Load the checked-out modules without importing NeMo models and training dependencies."""
    if not (checkout / ".git").exists():
        raise RuntimeError("Run git submodule update --init -- nemo-ref nemo-vtc")
    for name in (
        "nemo",
        "nemo.utils",
        "nemo.collections",
        "nemo.collections.asr",
        "nemo.collections.asr.parts",
        "nemo.collections.asr.parts.turbo_transducer",
    ):
        path = checkout.joinpath(*name.split("."))
        if name in sys.modules:
            if sys.modules[name].__path__ != [str(path)]:
                raise RuntimeError(f"Unexpected {name} import before checkout selection")
            continue
        package = ModuleType(name)
        package.__path__ = [str(path)]
        sys.modules[name] = package
        if "." in name:
            parent, child = name.rsplit(".", 1)
            setattr(sys.modules[parent], child, package)


def revision(path):
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=path, text=True).strip()


@cache
def build_info(capability, uuid):
    """Record the compiler actually used, including editable VTC checkouts."""
    from triton.backends.nvidia.compiler import get_ptxas, get_ptxas_version

    try:
        driver = subprocess.check_output(
            ["nvidia-smi", f"--id=GPU-{uuid}", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True,
            timeout=10,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        driver = None
    files = {
        "vtc": Path(find_spec("vtc").origin).parent / "_autodiff.py",
        "triton": Path(find_spec("triton").origin).parent / "_C/libtriton.so",
        "enzyme": distribution("enzyme-ad").locate_file("enzyme_ad/jax/enzyme_call.so"),
        "ptxas": Path(get_ptxas(capability).path),
    }
    digests = {}
    for name, path in files.items():
        if path.is_file():
            with path.open("rb") as f:
                digests[name] = hashlib.file_digest(f, "sha256").hexdigest()
    return {
        "driver": driver,
        "ptxas": str(files["ptxas"]),
        "ptxas_version": get_ptxas_version(capability).strip(),
        "sha256": digests,
    }


def run(arm, op, config, seed, phases, autotune):
    checkout = ROOT / f"nemo-{arm}"
    select_checkout(checkout)
    import torch

    from measurement import evaluate

    torch.set_num_threads(min(torch.get_num_threads(), 4))
    torch.manual_seed(seed)
    device = torch.cuda.get_device_properties(torch.cuda.current_device())
    with torch.cuda.stream(torch.cuda.Stream()):
        case = make_case(op, config, autotune)
        with case.settings():
            result = evaluate(case, arm == "vtc", seed, phases)

    sources = {}
    tuned = {name: str(k.best_config) for name, k in case.tuners.items() if hasattr(k, "best_config")}
    for name, module in sys.modules.items():
        if name.startswith("nemo.") and getattr(module, "__file__", None):
            sources[name] = str(Path(module.__file__).resolve().relative_to(checkout))
    if not sources:
        raise RuntimeError("No NeMo sources loaded")
    result.update(
        checkout=arm,
        commit=revision(checkout),
        sources=sources,
        tuning=tuned,
        dirty=bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=checkout)),
    )
    result["signature"].update(
        op=op,
        config=config,
        seed=seed,
        torch=str(torch.__version__),
        torch_commit=torch.version.git_version,
        matmul_precision=torch.get_float32_matmul_precision(),
        bf16_reduced_precision_reduction=torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
        fp16_reduced_precision_reduction=torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        omegaconf=version("omegaconf"),
        triton=version("triton"),
        vtc=version("vtc"),
        enzyme_ad=version("enzyme-ad"),
        cuda=torch.version.cuda,
        python=platform.python_version(),
        gpu=device.name,
        device=str(device.uuid),
        capability=[device.major, device.minor],
        memory_bytes=device.total_memory,
        build=build_info(device.major * 10 + device.minor, str(device.uuid)),
        protocol=2,
        autotune=autotune,
    )
    return result


def compare(ref, vtc):
    if ref["signature"] != vtc["signature"]:
        different = [k for k, v in ref["signature"].items() if vtc["signature"].get(k) != v]
        raise ValueError(f"Checkouts differ in {different}")
    if ref["timings"].keys() != vtc["timings"].keys():
        raise ValueError("Timing phases differ")
    ratios = {}
    for phase, reference in ref["timings"].items():
        a, b = reference["runs_us"], vtc["timings"][phase]["runs_us"]
        ratios[phase] = {}
        for scope in ("kernel", "phase"):
            if scope in a and scope in b:
                x, y = median(a[scope]), median(b[scope])
                ratios[phase][scope] = y / x
                print(f"{phase} {scope}  NeMo {x:.3f} us  VTC {y:.3f} us  VTC / NeMo {y / x:.3f}x")
    return ratios


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--op", choices=["all", *CONFIGS], help="default rnnt-kl, all for diagnostics")
    parser.add_argument("--config", help="one named configuration, or all (default is first listed)")
    parser.add_argument(
        "--diagnostics", action="store_true", help="check known reference failures separately"
    )
    parser.add_argument("--autotune", action="store_true", help="allow the upstream configuration searches")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--phase", choices=["backward", "forward-backward", "both"], default="backward")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/nemo")
    args = parser.parse_args()
    if args.list:
        for name, configs in CONFIGS.items():
            notes = f"  [diagnostics: {', '.join(DIAGNOSTICS[name])}]" if name in DIAGNOSTICS else ""
            print(f"{name:20} {', '.join(configs)}{notes}")
        return

    args.op = args.op or ("all" if args.diagnostics else "rnnt-kl")
    selected = {}
    bench_commit = revision(ROOT)
    dirty = bool(
        subprocess.check_output(
            [
                "git",
                "status",
                "--porcelain",
                "--",
                "run-benchmark.py",
                "benchmarks/nemo",
                "nemo-ref",
                "nemo-vtc",
            ],
            cwd=ROOT,
        )
    )
    if args.diagnostics:
        args.check_only = True
    suite = DIAGNOSTICS if args.diagnostics else CONFIGS
    if args.op != "all" and args.op not in suite:
        parser.error(f"No reference diagnostics for {args.op}")
    for name in suite if args.op == "all" else [args.op]:
        configs = suite[name]
        if args.config not in (None, "all", *configs):
            parser.error(f"{name} accepts {', '.join(configs)}")
        for config in configs if args.config == "all" else [args.config or configs[0]]:
            selected[name, config] = {
                "benchmark_commit": bench_commit,
                "benchmark_dirty": dirty,
                "diagnostic": args.diagnostics,
                "op": name,
                "config": config,
                "seed": args.seed,
            }
    phases = ("backward", "forward-backward") if args.phase == "both" else (args.phase,)
    failed = []
    for arm in ("ref", "vtc"):
        with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as worker:
            for (name, config), row in selected.items():
                label = f"{name}/{config}"
                try:
                    result = worker.submit(
                        run, arm, name, config, args.seed, () if args.check_only else phases, args.autotune
                    ).result()
                    row[arm] = result
                    error = max(e["l2"] for e in result["errors"].values())
                    print(f"{label:30} {arm:4} FP64 max relative L2 {error:.3g}", flush=True)
                    if arm == "vtc" and "errors" in row["ref"]:
                        row["vtc_over_ref"] = compare(row["ref"], result)
                except Exception as exc:  # noqa: BLE001 - keep an independent failure record per checkout
                    traceback.print_exc()
                    failed.append(f"{label}/{arm}")
                    failure = row.setdefault(arm, {"checkout": arm})
                    checkout = ROOT / f"nemo-{arm}"
                    if "commit" not in failure and (checkout / ".git").exists():
                        failure["commit"] = revision(checkout)
                    failure["error"] = f"{type(exc).__name__}: {exc}"
                if arm == "vtc":
                    mode = "check" if args.check_only else args.phase
                    if args.autotune:
                        mode += "-tuned"
                    path = args.output_dir / f"{name}-{config}-{args.seed}-{mode}.json"
                    write(path, row)
                    print(path, flush=True)
    if failed:
        raise SystemExit(f"Failed comparisons: {', '.join(failed)}")


if __name__ == "__main__":
    main()
