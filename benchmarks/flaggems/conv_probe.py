"""Bound a channel loop in the joint reverse of a tiled dot product."""

import argparse

import torch
import triton
import triton.language as tl
import vtc


@triton.jit
def tiles(x, w, bias, out, channels, STATIC: tl.constexpr):
    i = tl.arange(0, 16)
    acc = tl.zeros((16, 16), tl.float32)
    length = 48 if STATIC else channels
    for k in range(0, length, 16):
        a = tl.load(x + i[:, None] * 48 + k + i[None, :])
        b = tl.load(w + (k + i[:, None]) * 16 + i[None, :])
        acc = tl.dot(a, b, acc, input_precision="ieee")
    tl.store(out + i[:, None] * 16 + i[None, :], acc)


@triton.jit
def gathered(x, w, out, length, STATIC: tl.constexpr):
    i = tl.arange(0, 16)
    acc = tl.zeros((16, 16), tl.float32)
    reduction = 48 if STATIC else length
    for k in range(0, reduction, 16):
        j = k + tl.arange(0, 16)
        ci = j // 3
        tap = j % 3
        a = tl.load(
            x + ci[None, :] * 20 + i[:, None] + 2 * tap[None, :],
            mask=j[None, :] < reduction,
            other=0.0,
        )
        b = tl.load(
            w + j[:, None] * 16 + i[None, :], mask=j[:, None] < reduction, other=0.0
        )
        acc = tl.dot(a, b, acc, input_precision="ieee")
    tl.store(out + i[:, None] * 16 + i[None, :], acc)


def run(mode):
    torch.manual_seed(42)
    gather = mode.startswith("gather")
    x = torch.randn(16, 20 if gather else 48, device="cuda")
    w = torch.randn(48, 16, device="cuda")
    y = x.new_empty(16, 16)
    g = torch.randn_like(y)
    dx, dw = torch.zeros_like(x), torch.zeros_like(w)
    a, b = [t.cpu().double().requires_grad_() for t in (x, w)]
    source = (
        a.unfold(1, 5, 1)[:, :, ::2].permute(1, 0, 2).reshape(16, 48) if gather else a
    )
    expected = source @ b
    want = torch.autograd.grad(expected, (a, b), g.cpu().double())
    static = mode in ("static", "gather_static")
    placeholder = x if mode != "disjoint" else x.new_zeros(16)
    fn = gathered if gather else tiles
    extra = [] if gather else [placeholder]
    fn[(1,)](x, w, *extra, y, 48, static)
    torch.testing.assert_close(y.cpu(), expected.float(), atol=1e-5, rtol=3e-6)
    joint = mode != "input"
    active = ("x", "w") if joint else ("x",)
    vtc.autodiff(fn, fast_math=True, zeroed_grad_args=active)[(1,)](
        vtc.Duplicated(x, dx),
        vtc.Duplicated(w, dw) if joint else vtc.Const(w),
        *(vtc.Const(arg) for arg in extra),
        vtc.DuplicatedNoNeed.from_seed(g),
        48,
        static,
    )
    for v, r in zip((dx, dw) if joint else (dx,), want):
        torch.testing.assert_close(v.cpu(), r.float(), atol=1e-5, rtol=3e-6)
    print(mode, "passes FP64")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode",
        choices=["input", "joint", "static", "disjoint", "gather", "gather_static"],
    )
    run(parser.parse_args().mode)
