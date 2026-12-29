"""Check VTC on a reduction with both value and index outputs."""

import argparse
import torch
import triton
import triton.language as tl
import vtc


@triton.jit
def earlier(a, i, b, j):
    use_a = (a > b) | ((a == b) & (i < j))
    return tl.where(use_a, a, b), tl.where(use_a, i, j)


@triton.jit
def top(x, y, index, mode: tl.constexpr, reuse: tl.constexpr = False):
    col = tl.arange(0, 8)
    if mode == "read" or mode == "direct":
        row = tl.load(x + col)
        value, arg = tl.reduce((row, col), 0, earlier)
        if mode == "read":
            value = tl.load(x + arg)
        tl.store(y, value)
        tl.store(index, arg)
    else:
        r = tl.arange(0, 4)
        a = tl.load(x + 8 * r[:, None] + col[None, :])
        _, arg = tl.reduce((a, tl.broadcast_to(col[None, :], (4, 8))), 1, earlier)
        if reuse:
            arg = tl.load(index + r)
        else:
            tl.store(index + r, arg)
        tl.store(y + r, tl.load(x + 8 * r + arg))


def run(mode):
    x = torch.tensor([1.0, 3.0, 2.0, 4.0, 4.0, 2.0, 3.0, 1.0], device="cuda")
    if mode in ("vector", "reuse"):
        x = x.repeat(4, 1)
    dx = torch.zeros_like(x)
    ref = x.cpu().double().requires_grad_()
    gold, arg = ref.max(dim=-1)
    y = x.new_empty(gold.shape)
    idx = x.new_empty(arg.shape, dtype=torch.int64)
    seed = torch.full_like(y, -0.75)
    top[(1,)](x, y, idx, mode, False)
    torch.testing.assert_close(y.cpu(), gold.float())
    torch.testing.assert_close(idx.cpu(), arg)
    reuse = mode == "reuse"
    reverse = vtc.autodiff(
        top,
        fast_math=True,
        zeroed_grad_args=("x",),
        saved_output_args=("y",) if reuse else ("y", "index"),
    )
    reverse[(1,)](
        vtc.Duplicated(x, dx), vtc.Duplicated(y, seed), vtc.Const(idx), mode, reuse
    )
    (expected,) = torch.autograd.grad(gold, ref, seed.cpu().double())
    torch.testing.assert_close(dx.cpu(), expected.float())
    torch.testing.assert_close(idx.cpu(), arg)
    print("matched indices and gradients", idx.tolist())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("direct", "read", "vector", "reuse"))
    run(p.parse_args().mode)
