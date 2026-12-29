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


def probe(choice):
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
    parser.add_argument("case", choices=("log1p", "exp", "scan", "original"))
    torch.manual_seed(42)
    probe(parser.parse_args().case)
