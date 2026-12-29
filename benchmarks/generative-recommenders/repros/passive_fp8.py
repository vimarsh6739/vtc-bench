"""Isolate a passive low-precision output alongside an active one."""

import argparse

import torch
import triton
import triton.language as tl
import vtc


@triton.jit
def primal(X, Y, Q, Scale, N: tl.constexpr, REDUCE: tl.constexpr):
    i = tl.arange(0, N)
    a = tl.load(X + i)
    y = a * a
    tl.store(Y + i, y)
    if REDUCE:
        inv = 448.0 / tl.maximum(tl.max(tl.abs(y)), 1.0e-12)
        tl.store(Scale, 1.0 / inv)
        y = y * inv
    tl.store(Q + i, y.to(Q.dtype.element_ty))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fp32", action="store_true")
    parser.add_argument("--reduce", action="store_true")
    parser.add_argument("--saved", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(42)
    x = torch.randn(64, device="cuda", requires_grad=True)
    y, dy, dx = torch.empty_like(x), torch.randn_like(x), torch.zeros_like(x)
    q = torch.empty_like(x, dtype=torch.float32 if args.fp32 else torch.float8_e4m3fn)
    scale = torch.ones((), device="cuda")
    kwargs = dict(N=64, REDUCE=args.reduce, num_warps=1)
    primal[(1,)](x, y, q, scale, **kwargs)
    saved = (("Q", "Scale") if args.reduce else ("Q",)) if args.saved else ()
    reverse = vtc.autodiff(primal, fast_math=True, zeroed_grad_args=("X",), saved_output_args=saved)
    reverse[(1,)](
        vtc.Duplicated(x, dx), vtc.DuplicatedNoNeed.from_seed(dy), vtc.Const(q), vtc.Const(scale), **kwargs
    )
    (expected,) = torch.autograd.grad(x.square(), x, dy)
    torch.testing.assert_close(dx, expected)
    print("PASS")
