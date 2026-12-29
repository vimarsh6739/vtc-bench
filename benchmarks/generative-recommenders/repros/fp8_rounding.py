"""Separate mathematical FP8 rounding from rounding after FP32 dropout and scaling."""

import argparse
from pathlib import Path
import sys

import torch
from torch.nn import functional as F


def check(arm, op, config, dtype, seed):
    from cases import make_case
    from dropout import inline_mask

    case = make_case(op, config, dtype, seed, generated=arm == "vtc")
    inputs = case.tensors.values()
    values = [x.double() for x in inputs]
    math = values[0] if op == "fp8-row-scale" else case.oracle(*values)
    exact = case.auxiliary((math,))["codes"].to(torch.float8_e4m3fn)
    case.forward(*(x.cuda() for x in inputs))
    actual = case.auxiliary(None)["codes"].cpu()

    if op == "fp8-row-scale":
        combined = math.float()
    else:
        x, u, w, b = values
        n, width = x.shape
        gated = F.layer_norm(x, (width,), w, b, 1.0e-6)
        gate = u.sigmoid() if config == "concat" else F.silu(u)
        if config == "x":
            combined = torch.cat([x, gated * gate], 1).float()
        else:
            # Keep the same mathematical activation, then round in the order
            # used for each FP32 divide on the validation GPU. The generated
            # machine instructions use a reciprocal followed by a multiply.
            keep = inline_mask((1 << 40) + seed, n, width, 3, 0.375, 3 * width, False, spacing=width)
            activation = torch.cat([u, x, gated * gate], 1).float()
            combined = torch.where(keep, activation * torch.tensor(0.625).reciprocal(), 0.0)
    maximum = combined.abs().amax(1, keepdim=True).clamp_min(1.0e-12)
    scaled = combined * (maximum.reciprocal() * 448.0)
    predicted = scaled.to(torch.float8_e4m3fn)
    different = exact.view(torch.uint8) != actual.view(torch.uint8)
    print(arm, op, config, dtype, "FP64 disagreements", int(different.sum()))
    for row, col in different.nonzero().tolist()[:12]:
        unrounded = 448.0 * math[row, col] / math[row].abs().max()
        print(
            (row, col),
            "scaled FP64, FP32",
            float(unrounded),
            float(scaled[row, col]),
            "encoded math, staged, GPU",
            float(exact[row, col]),
            float(predicted[row, col]),
            float(actual[row, col]),
        )
    torch.testing.assert_close(predicted.view(torch.uint8), actual.view(torch.uint8), atol=0, rtol=0)
    print("PASS staged FP32 scaling", actual.numel(), "codes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("ref", "vtc"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    path = Path(__file__).resolve()
    sys.path[:0] = [str(path.parents[1]), str(path.parents[3] / f"generative-recommenders-{args.arm}")]
    for config, dtype in (("concat", torch.bfloat16), ("replay", torch.bfloat16), ("x", torch.float16)):
        check(args.arm, "fp8-hstu-output", config, dtype, args.seed)
    for dtype in (torch.bfloat16, torch.float16):
        for config in ("default", "transposed"):
            check(args.arm, "fp8-row-scale", config, dtype, args.seed)
