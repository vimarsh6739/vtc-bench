"""Grid-stride and data-dependent loops in a single active load and store."""

import argparse

import torch
import triton
import triton.language as tl
import vtc


@triton.jit
def grid_stride(x, y, n):
    base = tl.program_id(0) * 32
    while base < n:
        i = base + tl.arange(0, 32)
        a = tl.load(x + i, i < n, 1.0)
        tl.store(y + i, tl.log(a), i < n)
        base += tl.num_programs(0) * 32


@triton.jit
def recurrence(x, y, n, BOUNDED: tl.constexpr):
    i = tl.program_id(0) * 32 + tl.arange(0, 32)
    a = tl.load(x + i, i < n, 1.0)
    total = tl.log(a)
    for _ in range(9):
        a += 1.0
        total += tl.log(a)
    active = a <= 9.0
    if BOUNDED:
        total = tl.where(active, total + tl.log(a + 1.0), total)
    else:
        while tl.sum(active.to(tl.int32), 0) > 0:
            a = tl.where(active, a + 1.0, a)
            total = tl.where(active, total + tl.log(a), total)
            active = a <= 9.0
    tl.store(y + i, total, i < n)


def main(mode):
    torch.manual_seed(42)
    x = torch.rand(61, device="cuda") + 0.25
    seed = torch.randn_like(x)
    dx = torch.zeros_like(x)
    fn, args = (
        (grid_stride, ()) if mode == "grid" else (recurrence, (mode == "bounded",))
    )
    rev = vtc.autodiff(fn, fast_math=True, zeroed_grad_args=("x",))
    rev[(2,)](
        vtc.Duplicated(x, dx), vtc.DuplicatedNoNeed.from_seed(seed), x.numel(), *args
    )
    point = x.cpu().double().requires_grad_()
    value = point.log()
    if mode != "grid":
        for i in range(1, 10):
            value = value + (point + i).log()
    (want,) = torch.autograd.grad(value, point, seed.cpu().double())
    torch.testing.assert_close(dx.cpu().double(), want, rtol=3e-6, atol=1e-7)
    print("passed", mode)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("grid", "recurrence", "bounded"))
    main(parser.parse_args().mode)
