"""Compare one spherical-harmonic backward at a time in isolated CUDA workers."""

import argparse
import hashlib
import json
import multiprocessing
import os
import platform
import shutil
import subprocess
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from functools import cache
from importlib.metadata import version
from pathlib import Path
from statistics import median
from unittest.mock import patch

if __package__:
    from .cases import CASES, REFERENCE, ROOT, inventory
else:
    from cases import CASES, REFERENCE, ROOT, inventory

DTYPES = {"fp32": "float32", "fp64": "float64", "fp16": "float16", "bf16": "bfloat16"}
TRIALS = 3
REPLAYS = 59
TRIM = 21


def git(directory, *args):
    return subprocess.check_output(["git", *args], cwd=directory, text=True).strip()


def describe(kernel, grid):
    meta = kernel.metadata
    return dict(
        name=kernel.name,
        grid=list(grid),
        warps=meta.num_warps,
        stages=meta.num_stages,
        shared_bytes=meta.shared,
        registers=kernel.n_regs,
        ttir_atomics=kernel.asm["ttir"].count("tt.atomic_rmw"),
        ttir_seed_clears=kernel.asm["ttir"].count("enzyme.dead_seed_clear"),
        readonly_seeds=list(getattr(meta, "vtc_readonly_seeds", ())),
        spills=kernel.n_spills,
        cubin_sha256=hashlib.sha256(kernel.asm["cubin"]).hexdigest(),
    )


def inspect_launch(work):
    """Observe a warmed invocation, independently of the worker label."""
    from triton.compiler.compiler import CompiledKernel

    launches = []
    original = CompiledKernel.launch_metadata

    def observe(kernel, grid, stream, *args):
        launches.append((kernel, grid))
        return original(kernel, grid, stream, *args)

    with patch.object(CompiledKernel, "launch_metadata", observe):
        work.backward()
    return validate_dispatch(work, launches)


def validate_dispatch(work, launches):
    if work.special and not work.generated:
        if launches:
            raise RuntimeError("Expected the original PyTorch-only backward")
        return None
    if len(launches) != 1:
        raise RuntimeError(f"Expected one Triton backward, saw {len(launches)}")
    kernel, grid = launches[0]
    expected = "revdiffe" + work.case.stem + "_fwd" if work.generated else work.case.stem + "_bwd"
    if kernel.name != expected or tuple(grid) not in (work.grid, (*work.grid, 1, 1)):
        raise RuntimeError(f"Unexpected launch {kernel.name} {grid}, expected {expected} {work.grid}")
    return describe(kernel, work.grid)


def trial(events, kernel, full_backward):
    """Reject incomplete profiler traces before selecting a single GPU launch."""
    names = [e.name for e in events]
    count = len(names) // REPLAYS
    pattern = names[:count]
    if not count or names != pattern * REPLAYS:
        raise RuntimeError(f"Unstable GPU launch sequence in {len(events)} activities")
    if kernel is not None and pattern.count(kernel["name"]) != 1:
        raise RuntimeError(f"Cannot identify the measured kernel in {pattern}")
    indices = range(count) if full_backward else [pattern.index(kernel["name"])]
    samples = [
        sum(events[i * count + j].time_range.elapsed_us() for j in indices)
        for i in range(TRIM, REPLAYS - TRIM)
    ]
    if min(samples) <= 0:
        raise RuntimeError("Expected positive device activity times")
    return pattern, median(samples)


def measure(work, kernel):
    """Time one named VJP. The PyTorch control gets full backward GPU activity."""
    import torch
    from torch.profiler import ProfilerActivity, profile

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        work.backward()
    runs, names = [], None
    for _ in range(TRIALS):
        for _ in range(5):
            graph.replay()
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as capture:
            for _ in range(REPLAYS):
                graph.replay()
            torch.cuda.synchronize()
        events = sorted(
            (e for e in capture.events() if e.device_type == torch.autograd.DeviceType.CUDA),
            key=lambda e: e.time_range.start,
        )
        pattern, duration = trial(events, kernel, work.special)
        if runs and pattern != names:
            raise RuntimeError("GPU launch sequence changed between trials")
        names = pattern
        runs.append(duration)
    if not all(e["passed"] for e in work.check_gradient().values()):
        raise AssertionError("Graph replay failed the gradient check")
    work.check_inputs()
    return dict(runs_us=runs, median_us=median(runs), gpu_activities=names)


@cache
def environment():
    import torch

    props = torch.cuda.get_device_properties(0)
    driver = None
    if shutil.which("nvidia-smi"):
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
        )
        if not result.returncode and result.stdout.strip():
            driver = result.stdout.splitlines()[0].strip()
    return dict(
        driver=driver,
        python=platform.python_version(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        device=props.name,
        uuid=str(props.uuid),
        capability=list(torch.cuda.get_device_capability()),
        packages={k: version(k) for k in ("e3nn", "numpy", "vtc", "triton", "enzyme-ad")},
        ptxas=os.environ.get("TRITON_PTXAS_PATH"),
        ptxas_blackwell=os.environ.get("TRITON_PTXAS_BLACKWELL_PATH"),
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
    )


def run(arm, op, rows, dtype, seed, check_only, check_columns):
    checkout = ROOT / f"equitriton-{arm}"
    src = checkout / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    os.environ.pop("PATCH_E3NN", None)
    import torch

    import equitriton

    if __package__:
        from .workload import LIMITS, Workload
    else:
        from workload import LIMITS, Workload

    if Path(equitriton.__file__).resolve().parent != src / "equitriton":
        raise RuntimeError(f"Imported wrong checkout {equitriton.__file__}")
    torch.manual_seed(seed)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    precision = getattr(torch, DTYPES[dtype])
    with torch.cuda.stream(torch.cuda.Stream()):
        work = Workload(CASES[op], arm == "vtc", rows, precision, seed)
        errors = work.validate(check_columns)
        kernel = inspect_launch(work)
        # Check the original seed again immediately after the zero and optional one-hot calls.
        if work.check_gradient() != {k: errors[k] for k in ("dx", "dy", "dz")}:
            raise AssertionError("Gradient changed after restoring the cotangent")
        work.check_inputs()
        result = dict(
            environment=environment(),
            inputs_sha256=work.fingerprint,
            output_sha256=work.forward_digest,
            grid=list(work.grid),
            constexpr=list(work.args),
            backward=kernel,
            errors=errors,
            passed=all(e["passed"] for e in errors.values()),
            limits=LIMITS[precision],
            diagnostics=work.diagnostics,
            zero_seed_checked=True,
            inputs_preserved=True,
        )
        if not check_only and result["passed"]:
            result.update(measure(work, kernel))
    return result


def pair(case, ref, generated):
    for key in ("environment", "inputs_sha256", "grid", "constexpr", "limits"):
        if ref[key] != generated[key]:
            raise ValueError(f"{case.name}: mismatched {key}")
    if case.name == "direct-8" and "frozen_y_vs_e3nn" not in ref["diagnostics"]:
        raise ValueError("Missing frozen order-eight observation")
    if case.name != "direct-8" and ref["output_sha256"] != generated["output_sha256"]:
        raise ValueError(f"{case.name}: primal changed across checkouts")
    if case.name != "cumulative-1":
        for key in ("grid", "warps", "stages"):
            if ref["backward"][key] != generated["backward"][key]:
                raise ValueError(f"{case.name}: mismatched launch {key}")
    if not ref["passed"] or not generated["passed"]:
        return None
    if ("median_us" in generated) != ("median_us" in ref):
        raise ValueError("Incomplete timing pair")
    if "median_us" in generated:
        return generated["median_us"] / ref["median_us"]


def compare(ops, args):
    revisions = {}
    for arm in ("ref", "vtc"):
        checkout = ROOT / f"equitriton-{arm}"
        if not (checkout / ".git").exists():
            raise RuntimeError("Initialize equitriton-ref and equitriton-vtc first")
        revisions[arm] = {
            "commit": git(checkout, "rev-parse", "HEAD"),
            "dirty": bool(git(checkout, "status", "--porcelain")),
        }
    if revisions["ref"] != {"commit": REFERENCE, "dirty": False}:
        raise RuntimeError(f"Frozen reference checkout changed: {revisions['ref']}")
    inventory()
    report = dict(
        started=datetime.now(timezone.utc).isoformat(),
        benchmark=git(ROOT, "rev-parse", "HEAD"),
        runner_dirty=bool(
            git(ROOT, "status", "--porcelain", "--", "benchmarks/equitriton", "run-benchmark.py")
        ),
        checkouts=revisions,
        suite="equitriton",
        mode="ReverseModeCombined",
        fast_math=True,
        check_only=args.check_only,
        check_columns=args.check_columns,
        seed=args.seed,
        dtype=args.dtype,
        shape=[args.rows, 3],
        timing=dict(
            unit="us",
            trials=TRIALS,
            replays=REPLAYS,
            trim_each_end=TRIM,
            warmup_replays=5,
            statistic="median of trial medians",
            source="CUDA profiler activities in a warmed graph",
        ),
        cases={},
    )
    for op in ops:
        case = CASES[op]
        report["cases"][op] = dict(
            phase="backward_only",
            scope="full_backward_gpu_activity" if op == "cumulative-1" else "single_triton_kernel",
            control=case.control,
            width=case.width,
        )
    failed = False
    # Finish and terminate one worker before starting the other. Neither
    # process ever imports the other checkout or concurrently times its GPU.
    for arm in ("ref", "vtc"):
        with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as worker:
            for op, entry in report["cases"].items():
                try:
                    skip_timing = args.check_only or (arm == "vtc" and not entry.get("ref", {}).get("passed"))
                    result = worker.submit(
                        run, arm, op, args.rows, args.dtype, args.seed, skip_timing, args.check_columns
                    ).result()
                    entry[arm] = result
                    worst = max(v["l2"] for v in result["errors"].values())
                    bad = [k for k, v in result["errors"].items() if not v["passed"]]
                    failed |= bool(bad)
                    status = f"FAILED {','.join(bad)}" if bad else "passed"
                    if result["diagnostics"]:
                        status += " (see frozen reference discrepancy)"
                    print(f"{op:14} {arm} {status}, max relative L2 {worst:.3g}", flush=True)
                    if arm == "vtc" and "ref" in entry:
                        ratio = pair(CASES[op], entry["ref"], result)
                        if ratio is not None:
                            entry["vtc_over_ref"] = ratio
                            print(
                                f"  {entry['scope']} VTC / handwritten {ratio:.3f}x "
                                f"({result['median_us']:.3f} / {entry['ref']['median_us']:.3f} us)",
                                flush=True,
                            )
                except Exception:
                    failed = True
                    entry[arm + "_failure"] = traceback.format_exc()
                    print(f"{op} {arm} failed\n{entry[arm + '_failure']}", file=sys.stderr, flush=True)
    report["passed"] = not failed
    path = args.report or ROOT / "results" / (
        "equitriton-check.json" if args.check_only else "equitriton.json"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Report written to {path}")
    return int(failed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--coverage", action="store_true", help="audit both trees against the inventory")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--op", action="append", choices=[*CASES, "all"], help="repeat for a subset")
    selection.add_argument("--single-kernel", action="store_true", help="all nontrivial single Triton pairs")
    parser.add_argument("--rows", type=int, default=4099, help="number of (x, y, z) inputs")
    parser.add_argument("--dtype", choices=DTYPES, default="fp32")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument(
        "--check-columns", action="store_true", help="also check each projection with a one-hot seed"
    )
    parser.add_argument("--report", type=Path, help="JSON path, including for check-only runs")
    args = parser.parse_args()
    if args.list:
        for name, case in CASES.items():
            label = "PyTorch control" if name == "cumulative-1" else case.stem + "_bwd"
            print(
                f"{name:14} {case.stem}_fwd -> {label}"
                + (" (constant control)" if name == "direct-0" else "")
            )
        return 0
    if args.coverage:
        n, fwd, bwd = inventory()
        pairs = sum(not c.control for c in CASES.values())
        print(f"{n} definitions, {fwd} primals, {bwd} handwritten Triton backwards, {pairs} nontrivial pairs")
        return 0
    if args.rows < 1:
        parser.error("--rows must be positive")
    ops = args.op or ["direct-2"]
    if args.single_kernel or "all" in ops:
        ops = [name for name, case in CASES.items() if not args.single_kernel or not case.control]
    return compare(ops, args)


if __name__ == "__main__":
    raise SystemExit(main())
