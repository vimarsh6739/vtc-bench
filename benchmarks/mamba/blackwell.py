"""Check the full batch for upstream's 2048-token Blackwell regression."""

import argparse
import runpy
import sys
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=["ref", "vtc"])
    args = parser.parse_args()
    checkout = Path(__file__).resolve().parents[2] / ("mamba-" + args.arm)
    sys.path.insert(0, str(checkout))
    tests = runpy.run_path(str(checkout / "tests/ops/triton/test_mamba3_siso.py"))
    torch.manual_seed(42)
    inputs = tests["create_mamba3_siso_inputs"](
        16,
        2048,
        32,
        4,
        128,
        64,
        torch.bfloat16,
        "cuda",
        has_D=True,
        has_Z=True,
        has_input_states=True,
        requires_grad=False,
    )
    values = [inputs[k] for k in ("Q", "K", "V", "ADT", "DT", "Trap", "Q_bias", "K_bias", "Angles", "D", "Z")]
    ref, _ = tests["mamba3_siso_step_ref"](*values, Input_States=inputs["Input_States"])
    # return_final_states=False returns a single tensor. Unpacking the
    # result into out, *_ would silently select the first batch element.
    out = tests["mamba3_siso_combined"](
        *values, inputs["Input_States"], chunk_size=64, return_final_states=False
    )
    assert out.shape == ref.shape == (16, 2048, 32, 64)
    err = tests["relative_error"](out, ref, print_top_errors=False)
    print(args.arm, "upstream full-batch error", err)
    assert err < 5e-2


if __name__ == "__main__":
    main()
