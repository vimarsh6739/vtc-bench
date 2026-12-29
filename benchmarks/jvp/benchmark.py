"""Compare an upstream single-kernel JVP with VTC forward AD."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from importlib.metadata import version
import json
import multiprocessing
from pathlib import Path
import runpy
import shutil
from statistics import median
import subprocess
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SUITES = {
    "reward-hacking-propensity": ("qgdn-pre", "qrope"),
    "MirrorOPD-verl": ("opd-norm", "opd-rope", "opd-swiglu"),
    "DrainSinkhorn": ("sink-update", "sink-cost"),
    "latent-bounded-interfaces": ("region-norm", "region-qkv", "region-attn"),
    "rcm": ("wan-self", "wan-cross", "wan-sparse"),
    "tvm": ("tvm-attn",),
}
OPS = {op: repo for repo, names in SUITES.items() for op in names}
TUNABLE = {"rcm", "DrainSinkhorn"}


def fingerprint(values):
    import torch

    digest = hashlib.sha256()
    for value in values:
        digest.update(str((value.shape, value.stride(), value.dtype)).encode())
        digest.update(value.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return digest.hexdigest()


def inspect_launch(case, generated):
    from triton.compiler.compiler import CompiledKernel

    launches = []
    original = CompiledKernel.launch_metadata

    def observe(compiled, grid, stream, *args):
        scalars = [arg for arg in args if isinstance(arg, (int, float))]
        launches.append((compiled, list(grid), scalars))
        return original(compiled, grid, stream, *args)

    # Autotuning may launch many candidates. Only inspect the warmed call.
    case.launch()
    with patch.object(CompiledKernel, "launch_metadata", observe):
        kernel = case.launch()
    if len(launches) != 1 or launches[0][0] is not kernel:
        raise RuntimeError(f"Expected one warmed kernel, observed {len(launches)}")
    if kernel.name.startswith("fwddiffe") != generated:
        raise RuntimeError(f"Wrong JVP implementation: {kernel.name}")
    return launches[0]


def measure(case, kernel):
    import torch
    from torch.profiler import ProfilerActivity, profile

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        case.launch()
    runs = []
    for _ in range(3):
        for _ in range(5):
            graph.replay()
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as capture:
            for _ in range(59):
                graph.replay()
            torch.cuda.synchronize()
        events = sorted(
            (e for e in capture.events() if e.device_type == torch.autograd.DeviceType.CUDA),
            key=lambda e: e.time_range.start,
        )
        if len(events) != 59 or any(event.name != kernel for event in events):
            raise RuntimeError(f"Expected only {kernel} once per replay, got {len(events)} events")
        runs.append(median(e.time_range.elapsed_us() for e in events[21:-21]))
    return runs


def run(op, arm, seed, cache, check_only, autotune):
    repo = OPS[op]
    checkout = ROOT / f"{repo}-{arm}"
    if not (checkout / ".git").exists():
        raise RuntimeError(f"Run git submodule update --init {repo}-ref {repo}-vtc")
    if str(checkout) not in sys.path:
        sys.path.insert(0, str(checkout))
        sys.path.append(str(ROOT / "benchmarks"))
    import torch
    from ttir_study.cross_compile import kernel_code_hash

    create = runpy.run_path(str(ROOT / "benchmarks" / repo / "jvp.py"))["make_case"]
    torch.set_num_threads(min(8, torch.get_num_threads()))
    torch.manual_seed(seed)
    with torch.cuda.stream(torch.cuda.Stream()):
        options = {"autotune": autotune} if repo in TUNABLE else {}
        case = create(checkout, op, arm == "vtc", **options)
        inputs = fingerprint(case.inputs)
        kernel, grid, scalars = inspect_launch(case, arm == "vtc")
        meta = kernel.metadata
        binary = kernel.asm["cubin"]
        code = (
            kernel_code_hash(binary) if shutil.which("llvm-readobj") else hashlib.sha256(binary).hexdigest()
        )
        signature = dict(
            op=op,
            arm=arm,
            seed=seed,
            inputs=inputs,
            code=code,
            grid=grid,
            scalars=scalars,
            kernel=kernel.name,
            warps=meta.num_warps,
            stages=meta.num_stages,
            shared=meta.shared,
            registers=kernel.n_regs,
            spills=kernel.n_spills,
            device=str(torch.cuda.get_device_properties(0).uuid),
            torch=str(torch.__version__),
            triton=version("triton"),
        )
        row = dict(
            signature=signature,
            errors=case.check(),
            commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip(),
        )
        if arm == "vtc":
            row.update(vtc=version("vtc"), compiler=version("enzyme-ad"))
        if not check_only:
            previous = next((r for r in cache if r["signature"] == signature), None)
            if previous:
                row.update(runs_us=previous["runs_us"], reused=True)
            else:
                row.update(runs_us=measure(case, kernel.name), reused=False)
                case.check()
        if fingerprint(case.inputs) != inputs:
            raise AssertionError("The kernel changed an input")
        return row


def report(op, path, cache, ref, vtc, check_only, autotune):
    paired = ["inputs", "device", "torch", "triton"]
    if not autotune or OPS[op] not in TUNABLE:
        paired.extend(["grid", "warps", "stages"])
    for key in paired:
        if ref["signature"][key] != vtc["signature"][key]:
            raise RuntimeError(f"Mismatched {key} across checkouts")
    if check_only:
        return

    for arm, result in (("ref", ref), ("vtc", vtc)):
        reused = " (cached)" if result["reused"] else ""
        print(f"{arm} {median(result['runs_us']):.3f} us{reused}")
        cache = [r for r in cache if r["signature"] != result["signature"]]
        cache.append(result)
    ratio = median(vtc["runs_us"]) / median(ref["runs_us"])
    print(f"{op} VTC / upstream time {ratio:.3f}x")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"vtc_over_ref": ratio, "measurements": cache}, indent=2) + "\n")


def compare(ops, args):
    paths = {op: args.output_dir / f"{op}.json" for op in ops}
    cache = {
        op: (json.loads(path.read_text())["measurements"] if not args.check_only and path.exists() else [])
        for op, path in paths.items()
    }
    references = {}
    for arm in ("ref", "vtc"):
        # One process per checkout. Avoid importing two versions of a package
        # in the same interpreter or profiling both on the GPU concurrently.
        with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as worker:
            for op in ops:
                history = [] if args.retime else cache[op]
                result = worker.submit(
                    run, op, arm, args.seed, history, args.check_only, args.autotune
                ).result()
                errors = " ".join(f"{k}={v['l2']:.3g}" for k, v in result["errors"].items())
                print(
                    f"{op} {arm} {result['signature']['kernel']} passed FP64, relative L2 {errors}",
                    flush=True,
                )
                if arm == "ref":
                    references[op] = result
                else:
                    report(op, paths[op], cache[op], references[op], result, args.check_only, args.autotune)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="list runnable kernel comparisons")
    parser.add_argument("--op", choices=[*OPS, "all"], default="qgdn-pre")
    parser.add_argument(
        "--autotune",
        action="store_true",
        help="search rCM and DrainSinkhorn upstream schedules on both sides",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "jvp")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-only", action="store_true", help="skip profiling and timing cache writes")
    mode.add_argument("--retime", action="store_true", help="replace matching measurements")
    args = parser.parse_args()
    if args.list:
        for op, repo in OPS.items():
            print(f"{op:16} {repo}")
        return
    if args.autotune and args.op != "all" and OPS[args.op] not in TUNABLE:
        parser.error(
            "--autotune applies only to rCM and DrainSinkhorn, the other kernels already use their upstream schedules"
        )
    for group in SUITES.values() if args.op == "all" else [(args.op,)]:
        compare(group, args)


if __name__ == "__main__":
    main()
