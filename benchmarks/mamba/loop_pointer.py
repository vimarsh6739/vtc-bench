"""An FP32 cotangent of BF16 data loaded by a loop-carried pointer."""

import argparse

import torch
import triton
import triton.language as tl
import vtc


@triton.jit
def product(X, Y, Out, stride, INDEXED: tl.constexpr):
    i = tl.arange(0, 32)
    h = tl.arange(0, 16)
    acc = tl.zeros((32, 32), tl.float32)
    ptrs = X + i[:, None] + h[None, :] * stride
    for k in range(0, 128, 16):
        if INDEXED:
            x = tl.load(ptrs + k * stride)
        else:
            x = tl.load(ptrs)
            ptrs += 16 * stride
        y = tl.load(Y + i[None, :] + (k + h[:, None]) * 32)
        acc += tl.dot(x, y)
    tl.store(Out + i[:, None] * 32 + i[None, :], acc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--indexed", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(57)
    x, y = [torch.randn(128, 32, device="cuda", dtype=torch.bfloat16) for _ in range(2)]
    dx = torch.zeros_like(x, dtype=torch.float32)
    seed = torch.randn(32, 32, device="cuda")
    vtc.autodiff(product, fast_math=True, zeroed_grad_args=("X",))[(1,)](
        vtc.Duplicated(x, dx), vtc.Const(y), vtc.DuplicatedNoNeed.from_seed(seed), 32, args.indexed
    )
    leaf = x.double().requires_grad_()
    (want,) = torch.autograd.grad(leaf.T @ y.double(), leaf, seed.double())
    error = dx.double() - want
    assert error.norm() < 0.015 * want.norm()
    assert error.abs().max() < 0.04 * want.abs().max()
