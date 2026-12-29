"""A conditional containing a reduction loop in a scalar loss."""

import argparse
import torch
import triton
import triton.language as tl
import vtc


@triton.jit
def loss(x, counts, y, BRANCH: tl.constexpr):
    row = tl.program_id(0)
    n = tl.load(counts + row)
    i = tl.arange(0, 32)
    v = tl.load(x + row * 32 + i)
    total = tl.full((), 0.0, tl.float32)
    if BRANCH and n == 1:
        pivot = tl.load(x + row * 32)
        total = tl.sum(tl.where(v > pivot, v - pivot, 0.0))
    else:
        for j in range(0, 32):
            pivot = tl.load(x + row * 32 + j)
            total += tl.sum(tl.where((j < n) & (v > pivot), v - pivot, 0.0))
    tl.store(y + row, total)


def run(branch):
    torch.manual_seed(528)
    x = torch.randn(3, 32, device="cuda")
    n = torch.tensor([1, 3, 0], device="cuda", dtype=torch.int32)
    g = torch.tensor([-1.5, 0.5, 1.0], device="cuda")
    y = torch.empty_like(g)
    dx = torch.zeros_like(x)
    a = x.cpu().double().requires_grad_()
    expected = torch.stack(
        [(row[:, None] - row[None, :m]).relu().sum() for row, m in zip(a, n.tolist())]
    )
    (want,) = torch.autograd.grad(expected, a, g.cpu().double())
    loss[(3,)](x, n, y, branch)
    torch.testing.assert_close(y.cpu(), expected.float())
    vtc.autodiff(loss, fast_math=True, zeroed_grad_args=("x",))[(3,)](
        vtc.Duplicated(x, dx), vtc.Const(n), vtc.DuplicatedNoNeed.from_seed(g), branch
    )
    torch.testing.assert_close(dx.cpu(), want.float())
    print("passes FP64")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("form", choices=("branch", "loop"))
    run(p.parse_args().form == "branch")
