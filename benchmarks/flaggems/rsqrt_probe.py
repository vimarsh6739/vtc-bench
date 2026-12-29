"""Isolate the external reciprocal square root from the normalization code."""

import argparse
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice
import vtc


@triton.jit
def kernel(x, y, implementation: tl.constexpr):
    i = tl.arange(0, 32)
    a = tl.load(x + i)
    if implementation == "libdevice":
        z = libdevice.rsqrt(a)
    elif implementation == "triton":
        z = tl.rsqrt(a)
    else:
        z = 1 / tl.sqrt(a)
    tl.store(y + i, z)


def check(impl):
    x = torch.linspace(0.25, 2.0, 32, device="cuda")
    y = torch.empty_like(x)
    g = torch.linspace(-0.8, 1.0, 32, device="cuda")
    dx = torch.zeros_like(x)
    a = x.cpu().double().requires_grad_()
    r = torch.rsqrt(a)
    kernel[(1,)](x, y, impl)
    torch.testing.assert_close(y.cpu(), r.float())
    (want,) = torch.autograd.grad(r, a, g.cpu().double())
    vtc.autodiff(kernel, fast_math=True, zeroed_grad_args=("x",))[(1,)](
        vtc.Duplicated(x, dx), vtc.DuplicatedNoNeed.from_seed(g), impl
    )
    torch.testing.assert_close(dx.cpu(), want.float())
    print(impl, "passes FP64")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("implementation", choices=["libdevice", "triton", "explicit"])
    check(p.parse_args().implementation)
