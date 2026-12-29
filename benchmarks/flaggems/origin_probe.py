"""Differentiate a two-component Euclidean norm at the origin without FlagGems."""

import torch
import triton
import triton.language as tl
import vtc


@triton.jit
def norm(x, y, z, RECIP: tl.constexpr):
    i = tl.arange(0, 32)
    a = tl.load(x + i)
    b = tl.load(y + i)
    square = a * a + b * b
    if RECIP:
        r = 1.0 / tl.rsqrt(square)
    else:
        r = tl.sqrt(square)
    tl.store(z + i, r)


def check(recip):
    x = torch.arange(32, device="cuda", dtype=torch.float32)
    y = x * -1.5
    z = torch.empty_like(x)
    g = torch.linspace(0.25, 1.5, 32, device="cuda")
    dx = torch.zeros_like(x)
    dy = torch.zeros_like(y)
    norm[(1,)](x, y, z, recip)
    vtc.autodiff(norm, fast_math=True, zeroed_grad_args=("x", "y"))[(1,)](
        vtc.Duplicated(x, dx),
        vtc.Duplicated(y, dy),
        vtc.DuplicatedNoNeed.from_seed(g),
        recip,
    )
    a = x.cpu().double().requires_grad_()
    b = y.cpu().double().requires_grad_()
    r = torch.sqrt(a * a + b * b)
    da, db = torch.autograd.grad(r, (a, b), g.cpu().double())
    print(
        "reciprocal",
        recip,
        "origin",
        dx[0].item(),
        dy[0].item(),
        "expected",
        da[0].item(),
        db[0].item(),
    )
    torch.testing.assert_close(z.cpu(), r.float())
    for observed, expected in zip((dx, dy), (da, db)):
        torch.testing.assert_close(observed[1:].cpu(), expected[1:].float())


if __name__ == "__main__":
    for reciprocal in (False, True):
        check(reciprocal)
