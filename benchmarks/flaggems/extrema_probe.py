"""Detect neutral padding in extremal ties and activity through integer counts."""

import argparse
import torch
import triton
import triton.language as tl
import vtc


@triton.jit
def reduce_row(x, y, mode: tl.constexpr):
    i = tl.arange(0, 8)
    ok = i < 5
    a = tl.load(x + i, mask=ok, other=float("-inf"))
    top = tl.max(a, 0)
    if mode == "flat":
        r = top
    else:
        selected = ok & (a == top)
        if mode == "integer":
            n = tl.sum(selected.to(tl.int32), 0).to(tl.float32)
        elif mode == "uitofp":
            n = tl.sum(selected.to(tl.float64), 0)
        else:
            n = tl.sum(tl.where(selected, 1.0, 0.0), 0)
        r = tl.sum(tl.where(selected, a, 0.0), 0) / n
    tl.store(y, r)


def run(mode):
    x = torch.full((5,), -torch.inf, device="cuda")
    y = x.new_empty(())
    seed = x.new_tensor(5.0)
    dx = torch.zeros_like(x)
    a = x.cpu().double().requires_grad_()
    gold = a.amax()
    (want,) = torch.autograd.grad(gold, a, seed.cpu().double())
    reduce_row[(1,)](x, y, mode)
    torch.testing.assert_close(y.cpu(), gold.float())
    rev = vtc.autodiff(
        reduce_row, fast_math=True, zeroed_grad_args=("x",), saved_output_args=("y",)
    )
    rev[(1,)](vtc.Duplicated(x, dx), vtc.Duplicated(y, seed), mode)
    print("generated", dx.tolist(), "expected", want.tolist())
    torch.testing.assert_close(dx.cpu(), want.float())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("integer", "float", "flat", "uitofp"))
    run(p.parse_args().mode)
