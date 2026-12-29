"""Isolate custom scan and libdevice limitations in logcumsumexp."""

import argparse
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice
import vtc


@triton.jit
def logadd(a, b):
    return tl.maximum(a, b) + libdevice.log1p(libdevice.exp(-tl.abs(a - b)))


@triton.jit
def testkernel(x, y, choice: tl.constexpr):
    i = tl.arange(0, 32)
    a = tl.load(x + i)
    if choice == "scan":
        out = tl.associative_scan(a, 0, logadd)
    elif choice == "log1p":
        out = libdevice.log1p(a)
    else:
        out = libdevice.exp(a)
    tl.store(y + i, out)


def internal(phase):
    """Check the other ATen entry, its tile scan and its in-place fan-in."""
    from pathlib import Path
    import sys
    from importlib import import_module

    sys.path.insert(
        0, str(Path(__file__).resolve().parents[2] / "flaggems-ref" / "src")
    )
    m = import_module("flag_gems.ops._logcumsumexp")
    width = 32
    x = torch.randn(2, width, device="cuda")
    g = torch.randn_like(x)
    y = torch.empty_like(x)
    z = torch.empty(2, device=x.device)
    full = x.cpu().double().reshape(-1).logcumsumexp(0).view_as(x)
    grid = (1, 2)
    if phase == "row":
        fn = m._logcumsumexp_kernel.jit_function
        args = (width, 1, width, False)
        grid = (2, 1)
        fn[grid](x, y, *args)
    else:
        fn = m._logcumsumexp_chunk_kernel.jit_function
        args = (2 * width, 1, 2, width, False)
        fn[grid](x, y, z, *args)
        torch.testing.assert_close(z, y[:, -1])
    gold = x.cpu().double().requires_grad_()
    local = gold.logcumsumexp(1)
    torch.testing.assert_close(y.cpu(), local.float())
    if phase == "carry":
        fn = m._logcumsumexp_fanin_kernel.jit_function
        actual = y.clone()
        fn[grid](actual, z, *args)
        torch.testing.assert_close(actual.cpu(), full.float())
        partial = y.cpu().double().requires_grad_()
        total = z.cpu().double().requires_grad_()
        result = torch.stack([partial[0], torch.logaddexp(partial[1], total[0])])
        want = torch.autograd.grad(result, (partial, total), g.cpu().double())
        dy = g.clone()
        dz = torch.zeros_like(z)
        vtc.autodiff(fn, fast_math=True, zeroed_grad_args=("chunk_total",))[grid](
            vtc.Duplicated(y, dy), vtc.Duplicated(z, dz), *args
        )
        torch.testing.assert_close(dy.cpu(), want[0].float())
        torch.testing.assert_close(dz.cpu(), want[1].float())
        return
    dx = torch.zeros_like(x)
    inputs = [vtc.Duplicated(x, dx), vtc.DuplicatedNoNeed.from_seed(g)]
    if phase == "tile":
        h = torch.randn_like(z)
        inputs.append(vtc.DuplicatedNoNeed.from_seed(h))
        (expected,) = torch.autograd.grad(
            (local, local[:, -1]), gold, (g.cpu().double(), h.cpu().double())
        )
    else:
        (expected,) = torch.autograd.grad(local, gold, g.cpu().double())
    vtc.autodiff(fn, fast_math=True, zeroed_grad_args=("inp",))[grid](*inputs, *args)
    torch.testing.assert_close(dx.cpu(), expected.float())


def probe(choice):
    if choice in ("row", "tile", "carry"):
        return internal(choice)

    x = torch.rand(32, device="cuda")
    y = torch.empty_like(x)
    g = torch.randn_like(x)
    dx = torch.zeros_like(x)
    if choice == "original":
        from pathlib import Path
        import sys

        sys.path.insert(
            0, str(Path(__file__).resolve().parents[2] / "flaggems-ref" / "src")
        )
        from flag_gems.ops.logcumsumexp import logcumsumexp_kernel

        fn = logcumsumexp_kernel.jit_function
        args = (32, 1, 32, 0)
    else:
        fn = testkernel
        args = (choice,)
    fn[(1,)](x, y, *args)
    a = x.cpu().double().requires_grad_()
    gold = (
        a.logcumsumexp(0)
        if choice in ("scan", "original")
        else getattr(torch, choice)(a)
    )
    torch.testing.assert_close(y.cpu(), gold.float())
    (expected,) = torch.autograd.grad(gold, a, g.cpu().double())
    reverse = vtc.autodiff(fn, fast_math=True, zeroed_grad_args=(fn.arg_names[0],))
    reverse[(1,)](vtc.Duplicated(x, dx), vtc.DuplicatedNoNeed.from_seed(g), *args)
    torch.testing.assert_close(dx.cpu(), expected.float())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "case", choices=("log1p", "exp", "scan", "original", "row", "tile", "carry")
    )
    torch.manual_seed(42)
    probe(parser.parse_args().case)
