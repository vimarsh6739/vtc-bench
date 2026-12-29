"""Compare reverse support for external libdevice calls and native Triton math."""

import argparse

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
import vtc


@triton.jit
def pointwise(X, Y, OP: tl.constexpr):
    i = tl.arange(0, 128)
    x = tl.load(X + i)
    if OP == "rsqrt":
        y = libdevice.rsqrt(x)
    elif OP == "exp":
        y = libdevice.fast_expf(x)
    elif OP == "divide":
        y = libdevice.fast_dividef(x, x + 1.0)
    elif OP == "approx":
        y = tl.fdiv(x, x + 1.0, approx=True)
    elif OP == "native-rsqrt":
        y = tl.rsqrt(x)
    elif OP == "native-exp":
        y = tl.exp(x)
    else:
        y = x / (x + 1.0)
    tl.store(Y + i, y)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "op", choices=("rsqrt", "exp", "divide", "approx", "native-rsqrt", "native-exp", "native-divide")
    )
    op = parser.parse_args().op
    torch.manual_seed(42)
    x = torch.linspace(0.25, 2.5, 128, device="cuda").requires_grad_()
    y = torch.empty_like(x)
    dx, dy = torch.zeros_like(x), torch.randn_like(x)
    a = x.double()
    expected = torch.rsqrt(a) if op.endswith("rsqrt") else torch.exp(a) if op.endswith("exp") else a / (a + 1)
    (ref,) = torch.autograd.grad(expected, (x,), dy.double())
    pointwise[(1,)](x, y, OP=op)
    torch.testing.assert_close(y, expected.float())
    print(op, "primal passed", flush=True)
    vjp = vtc.autodiff(pointwise, fast_math=True, zeroed_grad_args=("X",))
    vjp[(1,)](vtc.Duplicated(x, dx), vtc.DuplicatedNoNeed.from_seed(dy), OP=op)
    torch.testing.assert_close(dx, ref)
    print(op, "reverse passed")
