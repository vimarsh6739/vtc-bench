"""Disambiguate the external exponential from the Triton intrinsic."""

import argparse

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice
import vtc


@triton.jit
def elementwise(x, y, EXTERNAL: tl.constexpr):
    lane = tl.arange(0, 32)
    v = tl.load(x + lane)
    result = libdevice.exp(v) if EXTERNAL else tl.exp(v)
    tl.store(y + lane, result)


def run(variant, dtype):
    torch.manual_seed(42)
    x = torch.randn(32, dtype=dtype, device="cuda")
    y = torch.empty_like(x)
    g = torch.randn_like(x)
    dx = torch.zeros_like(x)
    extra = variant == "external"
    elementwise[(1,)](x, y, extra)
    reverse = vtc.autodiff(elementwise, fast_math=True, zeroed_grad_args=("x",))
    reverse[(1,)](vtc.Duplicated(x, dx), vtc.DuplicatedNoNeed.from_seed(g), extra)
    r = x.detach().cpu().double().requires_grad_()
    z = r.exp()
    (want,) = torch.autograd.grad(z, r, g.cpu().double())
    tol = 3e-6 if dtype == torch.float32 else 1e-11
    torch.testing.assert_close(y.cpu().double(), z, rtol=tol, atol=tol)
    torch.testing.assert_close(dx.cpu().double(), want, rtol=tol, atol=tol)
    print("passed", variant, dtype)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["external", "intrinsic"])
    parser.add_argument("--double", action="store_true")
    args = parser.parse_args()
    run(args.mode, torch.float64 if args.double else torch.float32)
