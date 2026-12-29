"""Inline a masked gather with an early return or a structured guard."""

import argparse

import torch
import triton
import triton.language as tl
import vtc


@triton.jit
def gather(X, Y, n, EARLY: tl.constexpr):
    pid = tl.program_id(0)
    if EARLY:
        if pid >= n:
            return
    if EARLY or pid < n:
        idx = pid * 32 + tl.arange(0, 32)
        tl.store(Y + idx, tl.load(X + idx))


@triton.jit
def wrapper(X, Y, n, EARLY: tl.constexpr):
    gather(X, Y, n, EARLY)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--early", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(42)
    x = torch.randn(3, 32, device="cuda")
    dx = torch.zeros_like(x)
    dy = torch.randn_like(x)
    vjp = vtc.autodiff(wrapper, fast_math=True, zeroed_grad_args=("X",), keep_temps=True)
    vjp[(5,)](vtc.Duplicated(x, dx), vtc.DuplicatedNoNeed.from_seed(dy), 3, EARLY=args.early)
    torch.testing.assert_close(dx, dy, atol=0, rtol=0)
    print("PASS")
