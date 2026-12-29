"""Differentiate the double-precision tanh call used by recurrent cells."""

import argparse

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice
import vtc


@triton.jit
def kernel(x, y, BOUNDED: tl.constexpr):
    i = tl.arange(0, 32)
    a = tl.load(x + i)
    if BOUNDED:
        sign = tl.where(a >= 0.0, 1.0, -1.0).to(tl.float64)
        e = tl.exp(-2.0 * sign * a)
        r = sign * ((1.0 - e) / (1.0 + e))
    else:
        r = libdevice.tanh(a)
    tl.store(y + i, r)


def run(bounded):
    x = torch.linspace(-3.0, 4.0, 32, device="cuda", dtype=torch.float64)
    x[0] = 0.0
    g = x.cos()
    dx = torch.zeros_like(x)
    y = torch.empty_like(x)
    a = x.cpu().requires_grad_()
    r = a.tanh()
    kernel[(1,)](x, y, bounded)
    torch.testing.assert_close(y.cpu(), r, rtol=1.0e-11, atol=1.0e-13)
    vtc.autodiff(kernel, fast_math=True, zeroed_grad_args=("x",))[(1,)](
        vtc.Duplicated(x, dx), vtc.DuplicatedNoNeed.from_seed(g), bounded
    )
    (want,) = torch.autograd.grad(r, a, g.cpu())
    torch.testing.assert_close(dx.cpu(), want, rtol=1.0e-11, atol=1.0e-13)
    print("passes FP64")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("form", choices=("intrinsic", "bounded"))
    run(p.parse_args().form == "bounded")
