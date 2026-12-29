"""A data-dependent skip around a loop of pairwise hinge terms."""

import argparse

import torch
import triton
import triton.language as tl
import vtc


@triton.jit
def margins(x, labels, y, n, skip: tl.constexpr, bounded: tl.constexpr):
    col = tl.arange(0, 16)
    keep = tl.load(labels + col) == 0
    acc = tl.full((), 0.0, tl.float32)
    if not skip or tl.sum(keep.to(tl.int32), 0) != 0:
        a = tl.load(x + col)
        end = tl.minimum(n, 32) if bounded else n
        for start in range(0, end, 8):
            row = start + tl.arange(0, 8)[:, None]
            b = tl.load(x + row, mask=row < n, other=0.0)
            margin = 1.0 - b + a
            use = (row < n) & keep & (margin > 0.0)
            acc += tl.sum(tl.sum(tl.where(use, margin, 0.0), 1), 0)
    tl.store(y, acc)


def run(mode):
    n = 29
    x = torch.arange(n, dtype=torch.float32, device="cuda") / 8
    mask = torch.arange(16, device=x.device) % 3
    y = x.new_empty(())
    g = x.new_full((), -0.25)
    dx = torch.zeros_like(x)
    opts = (n, mode != "mask", mode != "skip")
    margins[(1,)](x, mask, y, *opts)
    ref = x.cpu().double().requires_grad_()
    expected = (1 - ref[:, None] + ref[:16]).relu()[:, mask.cpu() == 0].sum()
    torch.testing.assert_close(y.cpu(), expected.float())
    (want,) = torch.autograd.grad(expected, ref, g.cpu().double())
    reverse = vtc.autodiff(margins, fast_math=True, zeroed_grad_args=("x",))
    reverse[(1,)](
        vtc.Duplicated(x, dx), vtc.Const(mask), vtc.DuplicatedNoNeed.from_seed(g), *opts
    )
    torch.testing.assert_close(dx.cpu(), want.float())
    print("FP64 values and VJP passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("skip", "bounded", "mask"))
    run(parser.parse_args().mode)
