"""Isolate passive mask outputs in reverse mode without library wrappers."""

import argparse

import torch
import triton
import triton.language as tl
import vtc


@triton.jit
def gate(x, y, mask, BLOCK: tl.constexpr):
    i = tl.arange(0, BLOCK)
    keep = (i % 3) != 0
    value = tl.load(x + i)
    tl.store(mask + i, keep)
    tl.store(y + i, value * keep)


def run(use_bool):
    x = torch.linspace(-1.0, 1.0, 32, device="cuda")
    g = x.flip(0)
    dx = torch.zeros_like(x)
    out = torch.empty_like(x)
    mask = torch.empty_like(x, dtype=torch.bool if use_bool else torch.uint8)
    gate[(1,)](x, out, mask, BLOCK=32)
    before = mask.clone()
    reverse = vtc.autodiff(
        gate, fast_math=True, zeroed_grad_args=("x",), saved_output_args=("mask",)
    )
    reverse[(1,)](
        vtc.Duplicated(x, dx),
        vtc.DuplicatedNoNeed.from_seed(g),
        vtc.Const(mask),
        BLOCK=32,
    )
    a = x.cpu().double().requires_grad_()
    ref = a * ((torch.arange(32) % 3) != 0)
    (expected,) = torch.autograd.grad(ref, a, g.cpu().double())
    torch.testing.assert_close(out.cpu().double(), ref, rtol=0.0, atol=0.0)
    torch.testing.assert_close(dx.cpu().double(), expected, rtol=0.0, atol=0.0)
    assert torch.equal(mask, before)
    print("saved", mask.dtype, "passed")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dtype", choices=("bool", "byte"))
    run(cli.parse_args().dtype == "bool")
