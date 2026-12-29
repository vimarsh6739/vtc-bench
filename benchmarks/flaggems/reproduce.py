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
    elif FN == "acos":
        result = libdevice.acos(value)
    elif FN == "acosh":
        result = libdevice.acosh(value)
    elif FN == "asin":
        result = libdevice.asin(value)
    elif FN == "atan":
        result = libdevice.atan(value)
    elif FN == "atan2":
        result = libdevice.atan2(value, 2.0)
    elif FN == "atanh":
        result = libdevice.atanh(value)
    elif FN == "tan":
        result = libdevice.tan(value)
    elif FN == "asinh":
        result = libdevice.asinh(value)
    elif FN == "sinh":
        result = libdevice.sinh(value)
    elif FN == "exp2":
        result = libdevice.exp2(value)
    elif FN == "log1p":
        result = libdevice.log1p(value)
    elif FN == "log":
        result = libdevice.log(value)
    elif FN == "erfcx":
        result = libdevice.erfcx(value)
    elif FN == "erfc":
        result = libdevice.erfc(value)
    elif FN == "tanh":
        result = libdevice.tanh(value)
    elif FN == "cosh":
        result = libdevice.cosh(value)
    elif FN == "sin":
        result = libdevice.sin(value)
    elif FN == "cos":
        result = libdevice.cos(value)
    elif FN == "lgamma":
        result = libdevice.lgamma(value)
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


@triton.jit
def nested_offset(x, y, planes, tiles, width):
    pid = tl.program_id(0)
    base = tl.program_id(1) * tiles * 32
    for _ in range(
        tl.minimum(tl.cdiv(planes - tl.program_id(1), tl.num_programs(1)), 4)
    ):
        for k in range(tl.minimum(tl.cdiv(tiles - pid, tl.num_programs(0)), 4)):
            idx = (pid + k * tl.num_programs(0)) * 32 + tl.arange(0, 32)
            live = idx < tiles * 32
            j = idx % width
            i = (idx // width) % (tiles * 32 // width)
            off = base + i * width + j
            tl.store(y + off, tl.load(x + off, live, other=0.0), live)
        base += tl.num_programs(1) * 32 * tiles


@triton.jit
def row_norm(x, y, width, STATIC: tl.constexpr):
    n = 128 if STATIC else width
    lane = tl.arange(0, 32)
    acc = tl.full([32], 0.0, tl.float32)
    for start in range(0, n, 32):
        val = tl.load(x + start + lane)
        acc += val * val
    rms = tl.sqrt(tl.sum(acc, 0) / n + 1e-6)
    for start in range(0, n, 32):
        value = tl.load(x + start + lane)
        tl.store(y + start + lane, value / rms)


@triton.jit
def stream_logsoftmax(x, y, width, STATIC: tl.constexpr):
    n = 128 if STATIC else width
    lane = tl.arange(0, 32)
    m = tl.full([32], -float("inf"), tl.float32)
    z = tl.full([32], 0.0, tl.float32)
    for start in range(0, n, 32):
        val = tl.load(x + start + lane)
        new = tl.maximum(val, m)
        z = z * tl.exp(m - new) + tl.exp(val - new)
        m = new
    shift = tl.max(m, 0)
    den = tl.sum(z * tl.exp(m - shift), 0)
    for start in range(0, n, 32):
        value = tl.load(x + start + lane)
        tl.store(y + start + lane, value - shift - tl.log(den))


@triton.jit
def loop_product(x, y, width, STATIC: tl.constexpr):
    n = 128 if STATIC else width
    lane = tl.arange(0, 32)
    state = tl.full([32], 1.0, tl.float32)
    for start in range(0, n, 32):
        val = tl.load(x + start + lane)
        state *= 1.0 + 0.125 * val
    for start in range(0, n, 32):
        value = tl.load(x + start + lane)
        tl.store(y + start + lane, value * state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "fn",
        choices=(
            "erf",
            "exp",
            "pow",
            "acos",
            "acosh",
            "asin",
            "atan",
            "atan2",
            "atanh",
            "tan",
            "asinh",
            "sinh",
            "exp2",
            "log1p",
            "log",
            "erfc",
            "erfcx",
            "tanh",
            "cosh",
            "sin",
            "cos",
            "lgamma",
            "stream_runtime",
            "stream_static",
            "product_runtime",
            "product_static",
            "rms_runtime",
            "rms_static",
            "control",
            "while",
            "for",
            "carried",
            "bounded",
            "nested",
        ),
    )
    fn = parser.parse_args().fn
    torch.manual_seed(42)
    x = torch.randn(128, device="cuda")
    if fn in ("acos", "asin", "atanh", "tan", "log1p"):
        x = x.tanh() * 0.875
    elif fn == "acosh":
        x = x.abs() + 1.25
    elif fn in ("lgamma", "log"):
        x = x.abs() + 0.5
    y, dx = torch.empty_like(x), torch.zeros_like(x)
    seed = torch.randn_like(y)
    ref = x.cpu().double().requires_grad_()
    if fn in ("product_runtime", "product_static"):
        kernel, args = loop_product, (128, fn == "product_static")
        matrix = ref.view(4, 32)
        expected = (matrix * (1 + matrix * 0.125).prod(0)).view_as(ref)
    elif fn in ("stream_runtime", "stream_static"):
        kernel, args = stream_logsoftmax, (128, fn == "stream_static")
        expected = ref.log_softmax(dim=0)
    elif fn in ("rms_runtime", "rms_static"):
        kernel, args = row_norm, (128, fn == "rms_static")
        expected = ref / torch.sqrt(ref.square().mean() + 1e-6)
    elif fn == "nested":
        kernel, args, expected = nested_offset, (2, 2, 8), ref
    elif fn in ("carried", "bounded"):
        kernel, args, expected = carried_offset, (4, fn == "bounded"), ref
    elif fn in ("for", "while"):
        kernel, args, expected = plane_loop, (4, fn == "while"), ref
    else:
        kernel, args = external, (fn,)
        if fn == "atan2":
            expected = torch.atan2(ref, torch.full_like(ref, 2.0))
        elif fn == "erfcx":
            expected = torch.special.erfcx(ref)
        elif fn == "pow":
            expected = torch.square(ref)
        else:
            expected = getattr(torch, "exp" if fn == "control" else fn)(ref)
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
