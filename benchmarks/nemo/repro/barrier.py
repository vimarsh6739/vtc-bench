"""Reverse of a shifted, barrier-separated recurrence. No NeMo imports."""

import torch
import triton
import triton.language as tl
import vtc


@triton.jit
def shift(X, Y, WIDTH: tl.constexpr, ROWS: tl.constexpr):
    col = tl.arange(0, WIDTH)
    tl.store(Y + col, tl.load(X + col))
    tl.debug_barrier()
    for i in range(1, ROWS):
        prev = tl.load(Y + (i - 1) * WIDTH + (col + 1) % WIDTH)
        tl.store(Y + i * WIDTH + col, prev)
        tl.debug_barrier()


def main():
    width, rows = 128, 24
    x = torch.arange(width, device="cuda", dtype=torch.float32)
    y = torch.empty((rows, width), device="cuda")
    seed = x + 1
    expected = seed.roll(rows - 1)
    reverse = vtc.autodiff(shift, fast_math=True, zeroed_grad_args=("X",))
    for warps in (1, 4):
        for rep in range(5):
            dx = torch.zeros_like(x)
            dy = torch.zeros_like(y)
            dy[-1] = seed
            reverse[(1,)](vtc.Duplicated(x, dx), vtc.Duplicated(y, dy), width, rows, num_warps=warps)
            torch.testing.assert_close(y[-1], x.roll(1 - rows), rtol=0, atol=0)
            print(warps, rep, "mismatches", int((dx != expected).sum()))
            torch.testing.assert_close(dx, expected, rtol=0, atol=0)


if __name__ == "__main__":
    main()
