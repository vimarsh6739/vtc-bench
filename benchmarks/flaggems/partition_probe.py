"""Isolate the reverse loop bound and a separate product grouping issue."""

import argparse
import torch
import triton
import triton.language as tl
import vtc


@triton.jit
def mul(a, b):
    return a * b


@triton.jit
def blocks(x, y, n, steps, STATIC: tl.constexpr, WIDTH: tl.constexpr):
    group = tl.program_id(0).to(tl.int64)
    begin = group * (steps * WIDTH)
    stop = tl.minimum(begin + steps * WIDTH, n)
    p = tl.full((WIDTH,), 1, tl.float32)
    if STATIC:
        for k in range(steps):
            i = begin + k * WIDTH + tl.arange(0, WIDTH)
            p *= tl.load(x + i, i < n, 1.0)
    else:
        for j in range(begin, stop, WIDTH):
            i = j + tl.arange(0, WIDTH)
            p *= tl.load(x + i, i < n, 1.0)
    tl.store(y + group, tl.reduce(p, 0, mul))


def main(mode):
    torch.manual_seed(119)
    if mode == "striped":
        from flag_gems.ops.cumprod import reduce_then_scan_row

        x = torch.tensor([0.5, 2.0], device="cuda").repeat(2, 8193)
        y = torch.empty_like(x)
        reduce_then_scan_row(x, y, *x.shape, torch.float32)
        print("Non-finite outputs:", (~torch.isfinite(y)).sum().item())
        torch.testing.assert_close(y.cpu().double(), x.cpu().double().cumprod(-1))
        return
    x = torch.randn(729, device="cuda").sign()
    g = torch.randn(3, device="cuda")
    dx = torch.zeros_like(x)
    rev = vtc.autodiff(blocks, fast_math=True, zeroed_grad_args=("x",))
    static = mode == "static"
    rev[(3,)](
        vtc.Duplicated(x, dx),
        vtc.DuplicatedNoNeed.from_seed(g),
        x.numel(),
        1,
        static,
        256,
    )
    point = x.cpu().double().requires_grad_()
    expected = torch.stack([b.prod() for b in point.split(256)])
    torch.testing.assert_close(
        dx.cpu().double(), torch.autograd.grad(expected, point, g.cpu().double())[0]
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["dynamic", "static", "striped"])
    main(p.parse_args().mode)
