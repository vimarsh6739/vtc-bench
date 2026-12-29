"""Run original Mamba-3 tests, moving large reference data to CPU where necessary."""

import argparse
import os
import runpy
import sys
from pathlib import Path
from unittest.mock import patch


def check_mimo(ops):
    for test in (
        ops.test_dacs_segsum_correctness,
        ops.test_bwd_ddt_fused_correctness,
        ops.test_dacs_segsum_correctness_varlen,
        ops.test_bwd_dadt_fused_varlen_correctness,
    ):
        # These upstream functions return a bool instead of asserting.
        if not test():
            raise AssertionError(test.__name__)
        print("passed", test.__name__, flush=True)


def check_step(tests):
    """Keep the full 128 × 2345 decode workload on CUDA and move only the metric."""
    test = tests["test_mamba3_siso_step"]
    metric = tests["relative_error"]

    def cpu_error(ker, ref, *args, **kwargs):
        return metric(ker.cpu(), ref.cpu(), *args, **kwargs)

    # On the 32 GiB test card, advanced indexing in the original metric
    # runs out of memory after both CUDA computations have finished.
    with patch.dict(test.__globals__, relative_error=cpu_error):
        test()
    print("passed", test.__name__)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=["ref", "vtc"])
    parser.add_argument("suite", choices=["mimo", "siso", "step"])
    parser.add_argument(
        "--memory-fraction", type=float, help="optional PyTorch CUDA allocation limit for SISO"
    )
    args, options = parser.parse_known_args()
    root = Path(__file__).resolve().parents[2] / ("mamba-" + args.arm)
    if not (root / ".git").exists():
        parser.error("initialize the selected Mamba submodule first")
    os.chdir(root)
    sys.path.insert(0, str(root))
    os.environ["TRITON_F32_DEFAULT"] = "ieee"
    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    if args.suite != "siso" and (options or args.memory_fraction is not None):
        parser.error("extra pytest arguments and --memory-fraction apply only to SISO training")
    if args.suite == "step":
        check_step(runpy.run_path("tests/ops/triton/test_mamba3_siso.py"))
        return
    if args.suite == "mimo":
        from mamba_ssm.ops.triton.mamba3 import mamba3_mimo_utils as ops

        check_mimo(ops)
        return

    import pytest
    import torch

    if args.memory_fraction is not None:
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    # The unmodified quadratic reference otherwise exceeds this card's VRAM.
    with torch.autograd.graph.save_on_cpu():
        raise SystemExit(
            pytest.main(["-q", "-s", "--tb=short", "tests/ops/triton/test_mamba3_siso.py", *options])
        )


if __name__ == "__main__":
    main()
