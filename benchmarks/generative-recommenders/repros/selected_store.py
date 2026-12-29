"""A single store through a runtime choice of two output pointers."""

import argparse

import torch
import triton
import triton.language as tl
import vtc


@triton.jit
def split(X, A, B):
    row = tl.program_id(0)
    col = tl.arange(0, 32)
    if row == 0:
        dest = A + col
    else:
        dest = B + col
    tl.store(dest, tl.load(X + row * 32 + col))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--omit", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(42)
    x = torch.randn(2, 32, device="cuda")
    dx = torch.zeros_like(x)
    da, db = (torch.randn(32, device="cuda") for _ in range(2))

    def output(seed):
        if args.omit:
            return vtc.DuplicatedNoNeed.from_seed(seed)
        return vtc.Duplicated(torch.empty_like(seed), seed.clone())

    vjp = vtc.autodiff(split, fast_math=True, zeroed_grad_args=("X",))
    vjp[(2,)](vtc.Duplicated(x, dx), output(da), output(db))
    torch.testing.assert_close(dx, torch.stack((da, db)), rtol=0, atol=0)
    print("PASS")
