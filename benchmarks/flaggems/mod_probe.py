"""Probe floating remainders without importing FlagGems."""

import argparse

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
import vtc


@triton.jit
def primal(x, y, z, IMPL: tl.constexpr):
    i = tl.arange(0, 16)
    a = tl.load(x + i)
    b = tl.load(y + i)
    if IMPL == "libdevice":
        value = libdevice.fmod(a, b)
    elif IMPL == "rem":
        value = a % b
    elif IMPL == "reduce":
        q = a / b
        value = a - b * tl.where(q < 0.0, tl.ceil(q), tl.floor(q))
    else:
        value = a - b * tl.floor(a / b)
    tl.store(z + i, value)


def run(impl):
    a = torch.linspace(-2.25, 2.25, 16, device="cuda")
    b = torch.full_like(a, -0.5)
    g = torch.linspace(-1.0, 0.625, 16, device="cuda")
    x = a.cpu().double().requires_grad_()
    y = b.cpu().double().requires_grad_()
    z = (torch.remainder if impl == "floor" else torch.fmod)(x, y)
    out = torch.empty_like(a)
    primal[(1,)](a, b, out, impl)
    torch.testing.assert_close(out.cpu(), z.float())
    da, db = torch.zeros_like(a), torch.zeros_like(b)
    rev = vtc.autodiff(primal, fast_math=True, zeroed_grad_args=("x", "y"))
    rev[(1,)](
        vtc.Duplicated(a, da),
        vtc.Duplicated(b, db),
        vtc.DuplicatedNoNeed.from_seed(g),
        impl,
    )
    for got, ref in zip((da, db), torch.autograd.grad(z, (x, y), g.double().cpu())):
        torch.testing.assert_close(got.cpu(), ref.float())
    print(impl, "passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = ["rem", "libdevice", "reduce", "floor"]
    parser.add_argument("mode", choices=["all", *modes])
    mode = parser.parse_args().mode
    if mode == "all":
        for op in modes:
            try:
                run(op)
            except Exception as exc:
                print(op, str(exc)[-280:])
    else:
        run(mode)
