"""Fixed launches to distinguish VTC limitations from FlagGems integration errors."""

import argparse

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice
import vtc


@triton.jit
def external(x, y, FN: tl.constexpr):
    offsets = tl.arange(0, 128)
    value = tl.load(x + offsets)
    if FN == "erf":
        result = libdevice.erf(value)
    elif FN == "exp":
        result = libdevice.exp(value)
    elif FN == "pow":
        result = libdevice.pow(value, 2.0)
    else:
        result = tl.exp(value)
    tl.store(y + offsets, result)


@triton.jit
def plane_loop(x, y, count, USE_WHILE: tl.constexpr):
    plane = tl.program_id(0)
    step = tl.num_programs(0)
    lane = tl.arange(0, 32)
    if USE_WHILE:
        while plane < count:
            off = plane * 32 + lane
            tl.store(y + off, tl.load(x + off))
            plane += step
    else:
        for i in range(plane, count, step):
            off = i * 32 + lane
            tl.store(y + off, tl.load(x + off))


@triton.jit
def carried_offset(x, y, count, BOUNDED: tl.constexpr):
    stride = tl.num_programs(0)
    plane = tl.program_id(0)
    off = plane * 32 + tl.arange(0, 32)
    trips = tl.cdiv(count - plane, stride)
    if BOUNDED:
        trips = tl.minimum(trips, 4)
    for _ in range(trips):
        tl.store(y + off, tl.load(x + off))
        off += stride * 32


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "fn",
        choices=("erf", "exp", "pow", "control", "while", "for", "carried", "bounded"),
    )
    fn = parser.parse_args().fn
    torch.manual_seed(42)
    x = torch.randn(128, device="cuda")
    y, dx = torch.empty_like(x), torch.zeros_like(x)
    seed = torch.randn_like(y)
    ref = x.cpu().double().requires_grad_()
    if fn in ("carried", "bounded"):
        kernel, args, expected = carried_offset, (4, fn == "bounded"), ref
    elif fn in ("for", "while"):
        kernel, args, expected = plane_loop, (4, fn == "while"), ref
    else:
        kernel, args = external, (fn,)
        expected = {"pow": torch.square, "erf": torch.erf}.get(fn, torch.exp)(ref)
    (grad,) = torch.autograd.grad(expected, ref, seed.cpu().double())
    kernel[(1,)](x, y, *args, num_warps=4)
    torch.testing.assert_close(y.cpu().double(), expected, rtol=2e-6, atol=1e-7)
    reverse = vtc.autodiff(kernel, fast_math=True, zeroed_grad_args=("x",))
    reverse[(1,)](
        vtc.Duplicated(x, dx), vtc.DuplicatedNoNeed.from_seed(seed), *args, num_warps=4
    )
    torch.testing.assert_close(dx.cpu().double(), grad, rtol=2e-6, atol=1e-7)
    print(f"{fn} passes FP64")


if __name__ == "__main__":
    main()
