"""Test reverse with alternative stores and an early return without FlagGems."""

import argparse

import torch
import triton
import triton.language as tl
import vtc


@triton.jit
def choose_path(x, y, EXIT: tl.constexpr):
    i = tl.program_id(0)
    if EXIT:
        if i > 0:
            if tl.load(x + i) < 0.0:
                value = tl.load(x + i)
                tl.store(y + i, tl.exp(value))
                return
    j = i + tl.arange(0, 1)
    base = 0
    more = True
    while more:
        base += 1
        more = base < i
    for c in range(tl.minimum(base, 1)):
        value = tl.load(x + j + c)
        tl.store(y + j + c, tl.exp(value))


def run(mode):
    torch.manual_seed(42)
    x = torch.randn(64, device="cuda")
    seed = torch.randn_like(x)
    dx = torch.zeros_like(x)
    y = torch.empty_like(x)
    grid = (x.numel(),)
    exits = mode != "mask"
    choose_path[grid](x, y, exits)
    saved = mode != "combined"
    reverse = vtc.autodiff(
        choose_path,
        fast_math=True,
        zeroed_grad_args=("x",),
        saved_output_args=("y",) if saved else (),
    )
    out = vtc.Duplicated(y, seed) if saved else vtc.DuplicatedNoNeed.from_seed(seed)
    reverse[grid](vtc.Duplicated(x, dx), out, exits)
    r = x.cpu().double().requires_grad_()
    expected = r.exp()
    (want,) = torch.autograd.grad(expected, r, seed.cpu().double())
    torch.testing.assert_close(y.cpu().double(), expected, rtol=3e-6, atol=1e-6)
    torch.testing.assert_close(dx.cpu().double(), want, rtol=3e-6, atol=1e-6)
    print("passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["saved", "combined", "mask"])
    run(parser.parse_args().mode)
