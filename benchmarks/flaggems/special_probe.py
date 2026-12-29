"""Minimal probes for the special-function primals without FlagGems."""

import argparse

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
import vtc


@triton.jit
def evaluate(x, y, n, CALL: tl.constexpr):
    pid = tl.program_id(0)
    count = tl.num_programs(0)
    if CALL == "grid":
        for base in range(pid * 64, n, count * 64):
            i = base + tl.arange(0, 64)
            a = tl.load(x + i, i < n, other=0.5)
            tl.store(y + i, tl.sqrt(-2.0 * tl.log(a)), i < n)
    else:
        i = pid * 64 + tl.arange(0, 64)
        a = tl.load(x + i, i < n, other=0.5)
        if CALL == "ndtri":
            v = libdevice.normcdfinv(a)
        elif CALL == "inv":
            v = libdevice.erfinv(a)
        elif CALL == "tan" or CALL == "tan64":
            v = libdevice.tan(a)
        elif CALL == "div":
            v = libdevice.div_rn(1.0, a)
        elif CALL == "fast_div":
            v = libdevice.fast_dividef(1.0, a)
        elif CALL == "lgamma":
            v = libdevice.lgamma(a)
        elif CALL == "exp2":
            v = libdevice.exp2(a)
        elif CALL == "pow64":
            v = libdevice.pow(a, tl.full((), -3.0, tl.float64))
        elif CALL == "pow":
            v = libdevice.pow(a, -3.0)
        elif CALL == "exp":
            v = libdevice.exp(a)
        else:
            v = tl.sqrt(-2.0 * tl.log(a))
        tl.store(y + i, v, i < n)


def run(mode):
    n = 197
    x = torch.linspace(
        0.125,
        0.875,
        n,
        device="cuda",
        dtype=torch.float64 if mode in ("ndtri", "tan64", "pow64") else torch.float32,
    )
    y = torch.empty_like(x)
    dx = torch.zeros_like(x)
    g = torch.linspace(-0.25, 1.0, n, device="cuda", dtype=x.dtype)
    grid = (triton.cdiv(n, 64),)
    evaluate[grid](x, y, n, mode)
    p = x.cpu().double().requires_grad_()
    ref = dict(
        ndtri=torch.special.ndtri,
        inv=torch.erfinv,
        tan=torch.tan,
        tan64=torch.tan,
        div=torch.reciprocal,
        fast_div=torch.reciprocal,
        lgamma=torch.lgamma,
        exp2=torch.exp2,
        pow64=lambda a: a ** (-3),
        pow=lambda a: a ** (-3),
        exp=torch.exp,
    ).get(mode, lambda a: (-2 * a.log()).sqrt())(p)
    torch.testing.assert_close(y.cpu(), ref.to(x.dtype))
    rev = vtc.autodiff(evaluate, fast_math=True, zeroed_grad_args=("x",))
    rev[grid](vtc.Duplicated(x, dx), vtc.DuplicatedNoNeed.from_seed(g), n, mode)
    (want,) = torch.autograd.grad(ref, p, g.cpu().double())
    torch.testing.assert_close(dx.cpu(), want.to(x.dtype))
    print(mode, "passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = [
        "grid",
        "tile",
        "ndtri",
        "inv",
        "tan",
        "tan64",
        "div",
        "fast_div",
        "pow",
        "pow64",
        "lgamma",
        "exp2",
        "exp",
    ]
    parser.add_argument("call", choices=["all", *modes])
    mode = parser.parse_args().call
    if mode == "all":
        for op in modes:
            try:
                run(op)
            except Exception as exc:
                print(op, str(exc)[-230:])
    else:
        run(mode)
