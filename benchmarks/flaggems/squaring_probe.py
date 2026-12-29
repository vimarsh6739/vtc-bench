"""Check loop bounds through a float-to-integer cast for scaling and squaring."""

import argparse
import torch
import triton
import triton.language as tl
import vtc


@triton.jit
def square(x, count, y, BOUND: tl.constexpr):
    i = tl.arange(0, 16)
    off = i[:, None] * 16 + i[None, :]
    a = tl.load(x + off)
    s = tl.minimum(tl.maximum(tl.load(count), 0.0), 4096.0).to(tl.int32)
    if BOUND:
        s = tl.minimum(s, 4096)
    for _ in range(s):
        a = tl.dot(a, a, input_precision="ieee")
    tl.store(y + off, a)


def run(bound):
    torch.manual_seed(42)
    x = torch.randn(16, 16, device="cuda") * 0.125
    dx = torch.zeros_like(x)
    seed = torch.randn_like(x)
    y = torch.empty_like(x)
    count = torch.tensor([2.0], device="cuda")
    a = x.cpu().double().requires_grad_()
    t = a @ a
    ref = t @ t
    (grad,) = torch.autograd.grad(ref, a, seed.cpu().double())
    square[(1,)](x, count, y, bound, num_warps=1)
    torch.testing.assert_close(y.cpu().double(), ref, atol=1e-6, rtol=3e-6)
    reverse = vtc.autodiff(square, fast_math=True, zeroed_grad_args=("x",))
    reverse[(1,)](
        vtc.Duplicated(x, dx),
        vtc.Const(count),
        vtc.DuplicatedNoNeed.from_seed(seed),
        bound,
        num_warps=1,
    )
    torch.testing.assert_close(dx.cpu().double(), grad, atol=1e-6, rtol=3e-6)
    print("passed", bound)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--integer-bound", action="store_true")
    run(p.parse_args().integer_bound)
