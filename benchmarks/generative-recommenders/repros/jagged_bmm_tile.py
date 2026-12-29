"""Replay a single jagged BMM derivative tile, bypassing the forward tuner."""

import argparse
from pathlib import Path
import sys

import torch
import vtc


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--large", action="store_true")
    parser.add_argument("--runtime-k", action="store_true")
    parser.add_argument("--bf16", action="store_true")
    args = parser.parse_args()
    arm = "ref" if args.runtime_k else "vtc"
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / f"generative-recommenders-{arm}"))
    from generative_recommenders.ops.triton.triton_jagged import (
        jagged_dense_bmm_broadcast_add_kernel as primal,
    )

    torch.manual_seed(42)
    lengths = [83, 0, 141]
    m, n = (128, 256) if args.large else (64, 64)
    dtype = torch.bfloat16 if args.bf16 else torch.float32
    offsets = torch.tensor([0, *lengths], device="cuda").cumsum(0)
    x = torch.randn(sum(lengths), 35, device="cuda", dtype=dtype)
    w = torch.randn(3, 47, 35, device="cuda", dtype=dtype).transpose(1, 2)
    b = torch.randn(3, 47, device="cuda", dtype=dtype)
    leaves = x.requires_grad_(), w.requires_grad_(), b.requires_grad_()
    y = torch.cat(
        [a @ c + v for a, c, v in zip(x.double().split(lengths), w.double(), b.double(), strict=True)]
    )
    dy = torch.randn_like(y, dtype=dtype)
    refs = torch.autograd.grad(y, leaves, dy.double())
    vjp = vtc.autodiff(primal.fn, fast_math=True, zeroed_grad_args=("Jagged", "Dense", "Bias"))
    dx, dw, db = [torch.zeros_like(t) for t in leaves]
    vjp[(1, (141 + m - 1) // m, 3)](
        vtc.Const(offsets),
        vtc.Duplicated(x, dx),
        vtc.Duplicated(w, dw),
        vtc.Duplicated(b, db),
        vtc.DuplicatedNoNeed.from_seed(dy),
        128,
        47,
        35,
        35,
        *w.stride(),
        47,
        47,
        HAS_BIAS=True,
        ALLOW_TF32=False,
        BLOCK_M=m,
        BLOCK_N=n,
        BLOCK_K=32,
        ELEMENTWISE=False,
        num_warps=4,
        num_stages=3,
    )
    for name, grad, ref in zip(("dx", "dw", "db"), (dx, dw, db), refs, strict=True):
        print(name, "relative L2", float((grad.float() - ref.float()).norm() / ref.float().norm()))
        if not args.bf16:
            torch.testing.assert_close(grad, ref, rtol=1e-5, atol=2e-5)
