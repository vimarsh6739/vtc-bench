"""Compare pinned Liger Triton autograd functions to their VTC versions."""

import argparse
import json
import multiprocessing
import os
import subprocess
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from importlib.metadata import version
from pathlib import Path
from statistics import median

if __package__:
    from .cases import COMPOSITES, EXCLUDED, HOST_SYNC, OPS, inventory, make_case
    from .measurement import check, evaluate, measure
else:
    from cases import COMPOSITES, EXCLUDED, HOST_SYNC, OPS, inventory, make_case
    from measurement import check, evaluate, measure

ROOT = Path(__file__).resolve().parents[2]
DTYPES = {"bf16": "bfloat16", "fp32": "float32", "fp16": "float16"}


def run(op, arm, args, history):
    checkout = ROOT / f"liger-{arm}"
    if not (checkout / ".git").exists():
        raise RuntimeError("Initialize both Liger submodules before running")
    src = str(checkout / "src")
    if src not in sys.path:
        sys.path[:0] = [src, str(ROOT / "benchmarks")]
    # Import only the default Triton implementation in both workers.
    for key in list(os.environ):
        if key.startswith("LIGER_KERNEL_IMPL"):
            del os.environ[key]
    os.environ.setdefault("NVIDIA_TF32_OVERRIDE", "0")
    if args.dtype == "fp32":
        os.environ.setdefault("TRITON_F32_DEFAULT", "ieee")
    import liger_kernel.ops as ops
    import torch

    if Path(ops.__file__).resolve().parents[2] != checkout / "src":
        raise RuntimeError(f"Wrong Liger import: {ops.__file__}")
    torch.manual_seed(args.seed)
    torch.set_num_threads(min(6, torch.get_num_threads()))
    dtype = getattr(torch, DTYPES[args.dtype])
    with torch.cuda.stream(torch.cuda.Stream()):
        case = make_case(op, dtype, args.small)
        flags = dict(
            op=op,
            arm=arm,
            seed=args.seed,
            dtype=args.dtype,
            small=args.small,
            replay="eager" if op in HOST_SYNC else "graph",
        )
        row, restore, step, expected = evaluate(
            case, dtype, arm == "vtc", flags, inspect_code=not args.check_only
        )
        if not args.check_only:
            measure(row, restore, step, expected, dtype, history)
        if case.edge_check:
            row["edge_check"] = case.edge_check(check)
        row["commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip()
        if arm == "vtc":
            row.update(vtc=version("vtc"), compiler=version("enzyme-ad"))
        return row


def report(op, path, history, ref, vtc):
    for k in (
        "op",
        "inputs",
        "shapes",
        "outputs",
        "device",
        "torch",
        "triton",
        "seed",
        "dtype",
        "small",
        "phase",
        "protocol",
        "cuda",
        "tf32",
        "precision",
        "replay",
    ):
        if ref["signature"][k] != vtc["signature"][k]:
            raise ValueError(f"{op} mismatched {k}")
    if "runs_us" not in ref and "runs_us" not in vtc:
        return {}
    if ref["runs_us"].keys() != vtc["runs_us"].keys():
        raise ValueError(f"{op} mismatched measurement scopes")
    ratios = {}
    for scope in ("gpu_step", "kernel"):
        if scope not in ref["runs_us"]:
            continue
        a, b = median(ref["runs_us"][scope]), median(vtc["runs_us"][scope])
        ratios[scope] = b / a
        print(f"{op:24} {scope:8} Liger {a:9.3f} us  VTC {b:9.3f} us  VTC/Liger {b / a:.3f}x", flush=True)
    for row in (ref, vtc):
        history = [r for r in history if r["signature"] != row["signature"]] + [row]
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(
        json.dumps(dict(vtc_over_liger=ratios, measurements=history), indent=2, allow_nan=False) + "\n"
    )
    temp.replace(path)
    return ratios


def compare(names, args):
    paths = {name: args.output_dir / (name + ".json") for name in names}
    cache = {
        op: json.loads(p.read_text())["measurements"] if p.exists() and not args.check_only else []
        for op, p in paths.items()
    }
    results = {name: {} for name in names}
    failed = []
    # Keep each checkout in its own interpreter, pairing samples before
    # moving on so both arms see similar GPU clocks. Never overlap launches.
    with ExitStack() as stack:
        pools = {
            arm: stack.enter_context(ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")))
            for arm in ("ref", "vtc")
        }
        for op in names:
            for arm, pool in pools.items():
                history = [] if args.retime else cache[op]
                try:
                    row = pool.submit(run, op, arm, args, history).result()
                    results[op][arm] = row
                    error = max(e["l2"] for e in row["errors"].values())
                    print(
                        f"{op:24} {arm:4} FP64 max relative L2 {error:.3g}"
                        + (" (cached)" if row.get("reused") else ""),
                        flush=True,
                    )
                    if arm == "vtc" and "ref" in results[op] and "error" not in results[op]["ref"]:
                        ratios = report(op, paths[op], cache[op], results[op]["ref"], row)
                        if ratios:
                            results[op]["vtc_over_liger"] = ratios
                except Exception as exc:
                    # A reference failure must not suppress checking the VTC arm,
                    # or turn a missing measurement into an apparent speedup.
                    traceback.print_exc()
                    failed.append(f"{op}/{arm}")
                    results[op][arm] = {"error": f"{type(exc).__name__}: {exc}"}
                    print(f"{op:24} {arm:4} FAILED", flush=True)
    ranked = [
        (op, row["vtc_over_liger"]["kernel"])
        for op, row in results.items()
        if "kernel" in row.get("vtc_over_liger", {})
    ]
    if len(ranked) > 1:
        print("Single kernels by VTC/Liger (slowest first)")
        for op, ratio in sorted(ranked, key=lambda r: -r[1]):
            print(f"{op:32} {ratio:.3f}x")
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    if failed:
        raise SystemExit("Failed checks: " + ", ".join(failed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    select = parser.add_mutually_exclusive_group()
    select.add_argument("--list", action="store_true")
    select.add_argument(
        "--coverage", action="store_true", help="audit the frozen public ops and show exclusions"
    )
    select.add_argument(
        "--single-kernel", action="store_true", help="run all pairs with one differentiated launch"
    )
    select.add_argument("--op", action="append", choices=["all", *sorted(OPS)])
    select.add_argument("--full", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-only", action="store_true")
    mode.add_argument("--retime", action="store_true")
    parser.add_argument("--dtype", choices=DTYPES, default="bf16")
    parser.add_argument("--small", action="store_true", help="small shapes including masked tails")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/liger")
    parser.add_argument("--report", type=Path, help="write checks and any timings as JSON")
    args = parser.parse_args()
    if args.list:
        for name, cls in OPS.items():
            print(f"{name:24} {cls}")
        return
    if args.coverage:
        total = inventory(ROOT / "liger-ref" / "src" / "liger_kernel" / "ops" / "__init__.py")
        print(
            f"{len(OPS)}/{total} paired ({len(OPS) - len(COMPOSITES)} single-kernel, {len(COMPOSITES)} composite)"
        )
        for name, reason in EXCLUDED.items():
            print(f"{name} — {reason}")
        return
    names = args.op or ["relu_squared"]
    if args.single_kernel:
        names = [op for op in OPS if op not in COMPOSITES]
    compare(list(OPS) if args.full or "all" in names else list(dict.fromkeys(names)), args)


if __name__ == "__main__":
    main()
