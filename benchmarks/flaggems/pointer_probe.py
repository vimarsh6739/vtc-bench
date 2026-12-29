"""Saved output with a boolean mask, without FlagGems."""

import argparse
import torch
import triton
import triton.language as tl
import vtc


@triton.jit
def select(x, keep, y):
    i = tl.arange(0, 32)
    a = tl.load(x + i)
    flag = tl.load(keep + i)
    tl.store(y + i, tl.where(flag, tl.exp(a), 0.0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true")
    opt = parser.parse_args()
    torch.manual_seed(42)
    x = torch.randn(32, device="cuda") * 0.25
    keep = x > 0
    y = torch.empty_like(x)
    dx, dy = torch.zeros_like(x), torch.randn_like(y)
    select[(1,)](x, keep, y)
    vtc.autodiff(
        select,
        fast_math=True,
        zeroed_grad_args=("x",),
        saved_output_args=("y",) if opt.save else (),
    )[(1,)](
        vtc.Duplicated(x, dx),
        vtc.Const(keep),
        vtc.Duplicated(y, dy) if opt.save else vtc.DuplicatedNoNeed.from_seed(dy),
    )
    z = x.cpu().double().requires_grad_()
    ref = torch.where(keep.cpu(), z.exp(), 0.0)
    torch.testing.assert_close(y.cpu(), ref.float())
    torch.testing.assert_close(
        dx.cpu(), torch.autograd.grad(ref, z, dy.double().cpu())[0].float()
    )
    print("Forward and VJP passed")


if __name__ == "__main__":
    main()
