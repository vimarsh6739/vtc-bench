"""Reduce jagged broadcast-add to one column loop with an aliased block stride."""

import argparse

import torch
import triton
import triton.language as tl
import vtc


@triton.jit
def columns(X, B, Out, width, WIDTH: tl.constexpr, ADVANCE: tl.constexpr):
    rows = tl.arange(0, 16)
    cols = tl.arange(0, 64)
    p = rows[:, None] * width + cols[None, :]
    x_ptr = X + p
    b_ptr = B + cols
    y_ptr = Out + p
    for col in range(0, width if WIDTH is None else WIDTH, 64):
        mask = col + cols < width
        index = 0 if ADVANCE else col
        x = tl.load(x_ptr + index, mask=mask[None, :], other=0)
        b = tl.load(b_ptr + index, mask=mask, other=0)
        tl.store(y_ptr + index, x + b[None, :], mask=mask[None, :])
        if ADVANCE:
            x_ptr += 64
            b_ptr += 64
            y_ptr += 64


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("dynamic", "static", "indexed"))
    mode = parser.parse_args().mode
    torch.manual_seed(42)
    x = torch.randn(16, 79, device="cuda", requires_grad=True)
    b = torch.randn(79, device="cuda", requires_grad=True)
    dx, db = torch.zeros_like(x), torch.zeros_like(b)
    dy = torch.randn_like(x)
    expected = torch.autograd.grad(x + b, (x, b), dy)
    reverse = vtc.autodiff(columns, fast_math=True, zeroed_grad_args=("X", "B"))
    reverse[(1,)](
        vtc.Duplicated(x, dx),
        vtc.Duplicated(b, db),
        vtc.DuplicatedNoNeed.from_seed(dy),
        x.shape[1],
        WIDTH=None if mode == "dynamic" else x.shape[1],
        ADVANCE=mode != "indexed",
        num_warps=4,
    )
    torch.testing.assert_close((dx, db), expected)
    print("PASS", mode)
