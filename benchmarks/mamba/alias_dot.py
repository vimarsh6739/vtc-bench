"""A dynamic contraction with a passive operand and one active factor."""

import argparse

import torch
import triton
import triton.language as tl
import vtc


@triton.jit
def product(A, B, O, k, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    i = tl.arange(0, M)
    j = tl.arange(0, N)
    h = tl.arange(0, K)
    a = A + i[:, None] * k + h[None, :]
    b = B + j[None, :] * k + h[:, None]
    acc = tl.zeros((M, N), tl.float32)
    for p in range(tl.cdiv(k, K)):
        x = tl.load(a, h[None, :] < k - p * K, 0.0)
        y = tl.load(b, h[:, None] < k - p * K, 0.0)
        acc += tl.dot(x, y, input_precision="ieee")
        a += K
        b += K
    tl.store(O + i[:, None] * N + j[None, :], acc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--disjoint", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(313)
    x = torch.randn(64, 48, device="cuda")
    y = x.clone() if args.disjoint else x
    g = torch.randn(64, 64, device="cuda")
    dy = torch.zeros_like(y)
    vtc.autodiff(product, fast_math=True, zeroed_grad_args=("B",))[(1,)](
        vtc.Const(x),
        vtc.Duplicated(y, dy),
        vtc.DuplicatedNoNeed.from_seed(g),
        48,
        64,
        64,
        32,
        num_stages=2,
        num_warps=4,
    )
    a, b = x.double(), y.double().requires_grad_()
    (expected,) = torch.autograd.grad(a @ b.T, b, g.double())
    torch.testing.assert_close(dy.double(), expected, atol=2e-5, rtol=1e-5)
