"""Bound the reverse of a read-write loop and keep comparisons passive."""

import argparse

import torch
import triton
import triton.language as tl
import vtc


@triton.jit
def overwrite(x, count, MODE: tl.constexpr):
    pid = tl.program_id(0)
    step = tl.num_programs(0)
    if MODE == "runtime":
        for j in range(pid, count, step):
            idx = j * 32 + tl.arange(0, 32)
            tl.store(x + idx, tl.log(tl.load(x + idx)))
    elif MODE == "static":
        for k in range(3):
            j = pid + k * step
            idx = j * 32 + tl.arange(0, 32)
            value = tl.load(x + idx, j < count, 1.0)
            tl.store(x + idx, tl.log(value), j < count)
    else:
        idx = pid * 32 + tl.arange(0, 32)
        z = tl.load(x + idx)
        if MODE == "cast":
            result = (z > 0.0).to(tl.float32) - (z < 0.0).to(tl.float32)
        else:
            result = tl.where(z > 0.0, 1.0, tl.where(z < 0.0, -1.0, 0.0))
        tl.store(x + idx, tl.where(z != z, z, result))


def run(mode):
    loop = mode in ("runtime", "static")
    x = torch.arange(-80, 80, device="cuda", dtype=torch.float32)
    if loop:
        x = x.abs() + 0.125
    g = torch.linspace(1.0, -2.0, 160, device=x.device)
    plan = (2,) if loop else (5,)
    a = x.cpu().double().requires_grad_()
    ref = a.log() if loop else a.sgn()
    (want,) = torch.autograd.grad(ref, a, g.cpu().double())
    val = x.clone()
    overwrite[plan](val, 5, mode)
    torch.testing.assert_close(val.cpu(), ref.float())
    dx = g.clone()
    vtc.autodiff(overwrite, fast_math=True, strong_zero=True)[plan](
        vtc.Duplicated(x, dx), 5, mode
    )
    torch.testing.assert_close(dx.cpu(), want.float())
    print(mode, "passed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("runtime", "static", "cast", "select"))
    run(p.parse_args().mode)
