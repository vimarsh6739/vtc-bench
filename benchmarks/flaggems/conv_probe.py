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


@triton.jit
def evolving(x, w, out, length, STATIC: tl.constexpr):
    i = tl.arange(0, 16)
    acc = tl.zeros((16, 16), tl.float32)
    a_ptr = x + i[:, None] * 48 + i[None, :]
    b_ptr = w + i[:, None] * 16 + i[None, :]
    reduction = 48 if STATIC else length
    for k in range(0, reduction, 16):
        a = tl.load(a_ptr, mask=i[None, :] < reduction - k, other=0.0)
        b = tl.load(b_ptr, mask=i[:, None] < reduction - k, other=0.0)
        acc += tl.dot(a, b, input_precision="ieee")
        a_ptr += 16
        b_ptr += 16 * 16
    tl.store(out + i[:, None] * 16 + i[None, :], acc)


@triton.jit
def blocked_dot(x, w, y, TILE: tl.constexpr):
    i = tl.arange(0, 64)
    acc = tl.zeros((64, 64), tl.float32)
    for k in range(0, 96, TILE):
        j = k + tl.arange(0, TILE)
        a = tl.load(x + i[:, None] * 96 + j[None, :], mask=j[None, :] < 96, other=0.0)
        b = tl.load(w + j[:, None] * 64 + i[None, :], mask=j[:, None] < 96, other=0.0)
        acc = tl.dot(a, b, acc, input_precision="tf32x3")
    tl.store(y + i[:, None] * 64 + i[None, :], acc)


def tile_probe(mode):
    tile = 64 if mode == "wide" else 32
    opts = {} if tile == 64 else dict(num_stages=1)
    x = torch.randn(64, 96, device="cuda")
    w = torch.randn(96, 64, device="cuda")
    y = x.new_empty(64, 64)
    dx, dw = torch.zeros_like(x), torch.zeros_like(w)
    g = torch.randn_like(y)
    a, b = [t.cpu().double().requires_grad_() for t in (x, w)]
    ref = a @ b
    da, db = torch.autograd.grad(ref, (a, b), g.cpu().double())
    blocked_dot[(1,)](x, w, y, tile, **opts)
    vtc.autodiff(blocked_dot, fast_math=True, zeroed_grad_args=("x", "w"))[(1,)](
        vtc.Duplicated(x, dx),
        vtc.Duplicated(w, dw),
        vtc.DuplicatedNoNeed.from_seed(g),
        tile,
        **opts,
    )
    for r, e in zip((y, dx, dw), (ref, da, db)):
        torch.testing.assert_close(r.cpu(), e.float(), atol=3e-5, rtol=3e-6)
    print(mode, "passes FP64")


def run(mode):
    torch.manual_seed(42)
    if mode in ("wide", "narrow"):
        return tile_probe(mode)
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
    static = mode.endswith("static")
    advance = mode.startswith("evolving")
    placeholder = x if mode != "disjoint" else x.new_zeros(16)
    fn = evolving if advance else gathered if gather else tiles
    extra = [] if gather or advance else [placeholder]
    fn[(1,)](x, w, *extra, y, 48, static)
    torch.testing.assert_close(y.cpu(), expected.float(), atol=1e-5, rtol=3e-6)
    joint = mode != "input"
    active = ("w",) if advance else ("x", "w") if joint else ("x",)
    vtc.autodiff(fn, fast_math=True, zeroed_grad_args=active)[(1,)](
        vtc.Duplicated(x, dx) if "x" in active else vtc.Const(x),
        vtc.Duplicated(w, dw) if joint else vtc.Const(w),
        *(vtc.Const(arg) for arg in extra),
        vtc.DuplicatedNoNeed.from_seed(g),
        48,
        static,
    )
    for name, v, r in zip(("x", "w"), (dx, dw), want):
        if name not in active:
            continue
        torch.testing.assert_close(v.cpu(), r.float(), atol=1e-5, rtol=3e-6)
    print(mode, "passes FP64")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode",
        choices=[
            "input",
            "joint",
            "static",
            "disjoint",
            "gather",
            "gather_static",
            "evolving",
            "evolving_static",
            "wide",
            "narrow",
        ],
    )
    run(parser.parse_args().mode)
