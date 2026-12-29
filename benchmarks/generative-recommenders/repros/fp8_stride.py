"""Check FP8 output and bias strides using guard storage for padded rows."""

import argparse
from pathlib import Path
import sys
from unittest.mock import patch

import torch


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=("ref", "vtc"))
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / f"generative-recommenders-{args.arm}"))
    from generative_recommenders.ops.triton import triton_fp8 as fp8

    torch.manual_seed(42)
    rows, d, pitch = 4, 7, 10
    x = torch.randn(rows, pitch, device="cuda")[:, :d]
    w = torch.ones(d, device="cuda")
    b = torch.zeros_like(w)
    storage = torch.full((rows * pitch,), torch.nan, device="cuda").to(torch.float8_e4m3fn)
    output = storage[: rows * d].view(rows, d)
    original = torch.empty_like

    def allocate(t, *args, **kwargs):
        if t is x and kwargs.get("dtype") == torch.float8_e4m3fn:
            return output
        return original(t, *args, **kwargs)

    for name in ("standalone", "layer-norm-no-y"):
        storage.fill_(float("nan"))
        print(name)
        with patch.object(torch, "empty_like", allocate):
            if name == "standalone":
                q, _ = fp8.triton_quantize_fp8_per_row(x)
            else:
                _, q, *_ = fp8._layer_norm_fp8_quantize_fwd(x, w, b, 1.0e-6, False)
        assert q.data_ptr() == storage.data_ptr()
        written = storage.float().isfinite()
        print("input and output strides", x.stride(0), q.stride(0))
        print("unwritten elements inside result", int((~written[: rows * d]).sum()))
        print("written elements past result", int(written[rows * d :].sum()))
        if args.arm == "vtc":
            assert written[: rows * d].all() and not written[rows * d :].any()

    # The vector bias has no stride parameter of its own in the original
    # forward. The same values in a compact vector should give the same result.
    rows, columns, k = 37, 48, 64
    a = torch.randn(rows, k, device="cuda")
    b = torch.randn(columns, k, device="cuda")
    bias = torch.arange(2 * columns, dtype=torch.float32, device="cuda")[::2]
    qa, sa = fp8.triton_quantize_fp8_per_row(a)
    qb, sb = fp8.triton_quantize_fp8_per_row(b)

    def add(bias):
        return fp8.triton_fp8_rowwise_addmm(bias, a, b.T, qa, qb, sa, sb, torch.float32)

    error = (add(bias) - add(bias.contiguous())).abs().max()
    print("maximum output change with strided bias", error.item())
    if args.arm == "vtc":
        assert error.item() == 0
