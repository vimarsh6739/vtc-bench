"""Run the state-passing loop with a dynamic or a known trip count."""

import argparse

import torch
import triton
import triton.language as tl
import vtc


@triton.jit
def recurrence(X, Log, Y, n, FIXED: tl.constexpr):
    i = tl.arange(0, 128)
    state = tl.full((128,), 0.0, tl.float32)
    for t in range(FIXED if FIXED else n):
        state = tl.exp(tl.load(Log + t)) * state + tl.load(X + t * 128 + i)
    tl.store(Y + i, state)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixed", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(39)
    x = torch.randn(5, 128, device="cuda")
    log = -torch.rand(5, device="cuda")
    g = torch.randn(128, device="cuda")
    dx, dlog = torch.zeros_like(x), torch.zeros_like(log)
    vtc.autodiff(recurrence, fast_math=True, zeroed_grad_args=("X", "Log"))[(1,)](
        vtc.Duplicated(x, dx),
        vtc.Duplicated(log, dlog),
        vtc.DuplicatedNoNeed.from_seed(g),
        5,
        5 if args.fixed else 0,
        num_warps=4,
        num_stages=1,
    )
    u, v = x.double().requires_grad_(), log.double().requires_grad_()
    carry = torch.zeros_like(u[0])
    for step, scale in zip(u, v.exp(), strict=True):
        carry = carry * scale + step
    expected = torch.autograd.grad(carry, (u, v), g.double())
    for got, want in zip((dx, dlog), expected, strict=True):
        torch.testing.assert_close(got.double(), want, rtol=1e-5, atol=1e-5)
