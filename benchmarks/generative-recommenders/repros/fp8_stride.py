"""Observe the no-Y LayerNorm output stride with enough guard storage for either layout."""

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

    with patch.object(torch, "empty_like", allocate):
        _, q, *_ = fp8._layer_norm_fp8_quantize_fwd(x, w, b, 1.0e-6, False)
    assert q.data_ptr() == storage.data_ptr()
    written = storage.float().isfinite()
    print("input and output strides", x.stride(0), q.stride(0))
    print("unwritten elements inside result", int((~written[: rows * d]).sum()))
    print("written elements past result", int(written[rows * d :].sum()))
    if args.arm == "vtc":
        assert written[: rows * d].all() and not written[rows * d :].any()
