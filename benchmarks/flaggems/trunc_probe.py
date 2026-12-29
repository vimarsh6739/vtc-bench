"""Compare equivalent libdevice and native TTIR truncations in isolation."""

import argparse

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice
import vtc


@triton.jit
def fractional(x, out, EXTERNAL: tl.constexpr):
    i = tl.arange(0, 32)
    v = tl.load(x + i)
    if EXTERNAL:
        q = libdevice.trunc(v)
    else:
        q = tl.where(v >= 0.0, tl.floor(v), tl.ceil(v))
    tl.store(out + i, v - q)


def run(external):
    x = torch.linspace(-4.0, 3.75, 32, device="cuda")
    g = x.flip(0).contiguous()
    y = torch.empty_like(x)
    dx = torch.zeros_like(x)
    fractional[(1,)](x, y, external)
    reverse = vtc.autodiff(fractional, fast_math=True, zeroed_grad_args=("x",))
    reverse[(1,)](vtc.Duplicated(x, dx), vtc.DuplicatedNoNeed.from_seed(g), external)
    a = x.cpu().double().requires_grad_()
    z = a.frac()
    (expected,) = torch.autograd.grad(z, a, g.cpu().double())
    torch.testing.assert_close(y.cpu().double(), z, rtol=0.0, atol=0.0)
    torch.testing.assert_close(dx.cpu().double(), expected, rtol=0.0, atol=0.0)
    print("FP64 value and VJP passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("external", "native"))
    run(parser.parse_args().mode == "external")
