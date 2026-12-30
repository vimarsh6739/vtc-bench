"""Reproduce the Mamba-3 inline-PTX limitation without importing Mamba."""

import argparse

import torch
import triton
import triton.language as tl
import vtc


@triton.jit
def activation(X, Y, FN: tl.constexpr, ASM: tl.constexpr):
    i = tl.arange(0, 128)
    x = tl.load(X + i)
    if ASM:
        y = tl.inline_asm_elementwise(
            FN + ".approx.f32 $0, $1;",
            constraints="=f,f",
            args=[x],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )
    elif FN == "tanh":
        y = tl.extra.cuda.libdevice.tanh(x)
    elif FN == "cos":
        y = tl.cos(x)
    else:
        y = tl.sin(x)
    tl.store(Y + i, y)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fn", choices=("tanh", "cos", "sin"))
    p.add_argument("--builtin", action="store_true")
    args = p.parse_args()
    torch.manual_seed(33)
    x = torch.randn(128, device="cuda")
    g = torch.randn_like(x)
    dx = torch.zeros_like(x)
    out = torch.empty_like(x)
    vtc.autodiff(activation, fast_math=True, zeroed_grad_args=("X",))[(1,)](
        vtc.Duplicated(x, dx),
        vtc.Duplicated(out, g.clone()),
        args.fn,
        not args.builtin,
    )
    leaf = x.double().requires_grad_()
    ref = getattr(torch, args.fn)(leaf)
    (expected,) = torch.autograd.grad(ref, leaf, g.double())
    torch.testing.assert_close(out.double(), ref, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(dx.double(), expected, rtol=1e-5, atol=1e-6)
