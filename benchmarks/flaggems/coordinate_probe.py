"""The same two-channel affine grid stored by joining or interleaving."""

import argparse

import torch
import triton
import triton.language as tl
import vtc


@triton.jit
def coordinates(x, y, JOIN: tl.constexpr):
    i = tl.arange(0, 32)
    a = tl.load(x)
    b = tl.load(x + 1)
    u = a * i
    v = b + i
    if JOIN:
        tl.store(y + tl.arange(0, 64), tl.reshape(tl.join(u, v), (64,)))
    else:
        tl.store(y + 2 * i, u)
        tl.store(y + 2 * i + 1, v)


def run(join):
    torch.manual_seed(3)
    x = torch.randn(2, device="cuda")
    y = x.new_empty(64)
    seed = torch.randn_like(y)
    dx = torch.zeros_like(x)
    a = x.cpu().double().requires_grad_()
    i = torch.arange(32, dtype=torch.float64)
    z = torch.stack((a[0] * i, a[1] + i), dim=-1).flatten()
    (want,) = torch.autograd.grad(z, a, seed.cpu().double())
    coordinates[(1,)](x, y, join)
    torch.testing.assert_close(y.cpu(), z.float())
    vtc.autodiff(coordinates, fast_math=True, zeroed_grad_args=("x",))[(1,)](
        vtc.Duplicated(x, dx), vtc.DuplicatedNoNeed.from_seed(seed), join
    )
    torch.testing.assert_close(dx.cpu(), want.float())
    print("passed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("join", "strided"))
    run(p.parse_args().mode == "join")
