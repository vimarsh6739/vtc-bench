"""Measure the FP64-checked FLA backwards for the quick dashboard."""

import argparse
import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median


def measure(checkout, ops):
    # Both checkouts import as fla. The parent never imports either one.
    os.environ.update(FLA_DISABLE_BACKEND_DISPATCH="1", FLA_CACHE_MODE="disabled", FLA_CACHE_RESULTS="0")
    import causal_backward
    import loss_backward

    results = {}
    for op in ops:
        print(checkout, op, flush=True)
        if op == "based":
            result = causal_backward.measure(checkout, op, 1024, 100, 12, check_only=False, report=True)
        else:
            result = loss_backward.run(checkout, op, {}, check_only=False, combined=False, check_ref=True)
        results[op] = result
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--op", choices=("based", "ce", "grpo"), action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if len(set(args.op)) != len(args.op):
        parser.error("Specify each operator once")

    results = {}
    for arm in ("ref", "vtc"):
        with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as worker:
            results[arm] = worker.submit(measure, "fla-" + arm, args.op).result()
    report = {}
    for op in args.op:
        ref, vtc = results["ref"][op], results["vtc"][op]
        if ref["signature"]["inputs"] != vtc["signature"]["inputs"]:
            raise ValueError(f"Unmatched FLA inputs for {op}")
        ratio = median(vtc["runs_us"]) / median(ref["runs_us"])
        report[op] = {"ref": ref, "vtc": vtc, "vtc_over_ref": ratio}
        print(f"{op} handwritten / VTC {1 / ratio:.3f}x", flush=True)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
