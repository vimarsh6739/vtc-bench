"""Diagnose 0 * Inf in a singleton-height interpolation VJP."""

import argparse

import torch
import triton
import triton.language as tl
import vtc


@triton.jit
def tap(x, out, width, PER_PIXEL: tl.constexpr):
    row = tl.program_id(0)
    i = tl.arange(0, 32)
    if PER_PIXEL:
        fy = ((row * width + i) // width).to(tl.float32)
    else:
        fy = row.to(tl.float32)
    u = tl.load(x + i, mask=i < width, other=0.0)
    tl.store(out + i, u * fy, mask=i < width)


def run(flat):
    x = torch.ones(5, device="cuda")
    y = torch.empty_like(x)
    g = torch.zeros_like(x)
    g[2] = torch.inf
    dx = torch.zeros_like(x)
    a = x.double().cpu().requires_grad_()
    z = a * 0.0
    (want,) = torch.autograd.grad(z, a, g.double().cpu())
    tap[(1,)](x, y, 5, flat)
    torch.testing.assert_close(y.cpu(), z.float())
    vtc.autodiff(tap, fast_math=True, zeroed_grad_args=("x",))[(1,)](
        vtc.Duplicated(x, dx), vtc.DuplicatedNoNeed.from_seed(g), 5, flat
    )
    print("FP64", want.tolist(), "generated", dx.tolist())
    torch.testing.assert_close(dx.cpu(), want.float(), equal_nan=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("form", choices=("row", "pixel"))
    run(p.parse_args().form == "pixel")
