"""Run one warmed NeMo backward per case under Nsight Compute, without timing."""

import argparse
import json
import sys
from pathlib import Path
from unittest.mock import patch

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=["ref", "vtc"])
    parser.add_argument("cases", nargs="+", metavar="OP/CONFIG")
    parser.add_argument("--suite", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if len(set(args.cases)) != len(args.cases):
        parser.error("Each case must appear once")

    # Use the selected suite for both the case definitions and the checkout.
    sys.path.insert(0, str(args.suite.resolve() / "benchmarks/nemo"))
    import measurement
    from benchmark import CONFIGS, ROOT, revision, run

    if ROOT != args.suite.resolve():
        parser.error("Loaded a benchmark from a different checkout")
    choices = {f"{op}/{case}" for op, cases in CONFIGS.items() for case in cases}
    for label in args.cases:
        if label not in choices:
            parser.error(f"Unknown case {label}")

    def profile_backward(run_backward, triton_names, expected, precision, compare_kernel):
        # evaluate has already checked the cold, warmed, zero and repeated calls.
        # Only this additional backward is visible with --profile-from-start off.
        torch.cuda.synchronize()
        with torch.cuda.profiler.profile():
            values = run_backward()
            torch.cuda.synchronize()
        measurement.check(values, expected, precision)
        return triton_names

    rows = []
    with patch.object(measurement, "measure", profile_backward):
        for label in args.cases:
            op, config = label.split("/")
            result = run(args.arm, op, config, args.seed, ("backward",), autotune=False)
            # Keep profiling metadata separate from CUDA graph measurements.
            result["profiled"] = result.pop("timings")["backward"]
            rows.append(result)
            print(args.arm, label, *result["profiled"], flush=True)
    args.output.write_text(json.dumps({"benchmark_commit": revision(ROOT), "cases": rows}, indent=2) + "\n")


if __name__ == "__main__":
    main()
