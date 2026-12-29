"""Reproduce the unsupported tuple reduction without FlagGems."""

import torch, triton, triton.language as tl, vtc


@triton.jit
def merge(a, n, x, b, k, y):
    m = n + k
    d = b - a
    mean = a + d * k / m
    return mean, m, x + y + d * d * k * n / m


@triton.jit
def kernel(x, out):
    i = tl.arange(0, 32)
    a = tl.load(x + i)
    z = tl.full((32,), 0.0, tl.float32)
    n = tl.full((32,), 1.0, tl.float32)
    _, _, v = tl.reduce((a, n, z), 0, merge)
    tl.store(out, v / 32.0)


def validate():
    torch.manual_seed(42)
    x = torch.randn(32, device="cuda")
    g = torch.randn((), device="cuda")
    y = torch.empty_like(g)
    a = x.double().cpu().requires_grad_()
    f = a.var(correction=0)
    (ref,) = torch.autograd.grad(f, a, g.double().cpu())
    dx = torch.zeros_like(x)
    kernel[(1,)](x, y)
    torch.testing.assert_close(y.cpu(), f.float())
    vtc.autodiff(kernel, fast_math=True, zeroed_grad_args=("x",))[(1,)](
        vtc.Duplicated(x, dx), vtc.DuplicatedNoNeed.from_seed(g)
    )
    torch.testing.assert_close(dx.cpu(), ref.float())


if __name__ == "__main__":
    validate()
