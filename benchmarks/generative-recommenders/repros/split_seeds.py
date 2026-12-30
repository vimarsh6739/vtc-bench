"""Compare row guards and access masks for two jagged split outputs."""

import torch
import triton
import triton.language as tl
import vtc


@triton.jit
def split(X, Sizes, A, B, D, GUARDED: tl.constexpr):
    row = tl.program_id(0)
    start_a = tl.load(Sizes)
    start_b = tl.load(Sizes + 1)
    left = tl.load(Sizes + 2)
    n = tl.load(Sizes + 3)
    if not GUARDED or row < n:
        col = tl.arange(0, 128)
        valid = col < D
        if not GUARDED:
            valid = valid & (row < n)
        v = tl.load(X + (start_a + start_b + row) * D + col, mask=valid, other=0)
        tl.store(A + (start_a + row) * D + col, v, mask=valid & (row < left))
        tl.store(B + (start_b + row - left) * D + col, v, mask=valid & (row >= left))


def check(guard):
    torch.manual_seed(42)
    sizes = torch.tensor([0, 0, 2, 5], device="cuda")
    x = torch.randn(5, 67, device="cuda")
    a, b = torch.empty_like(x[:2]), torch.empty_like(x[2:])
    split[(9,)](x, sizes, a, b, 67, guard)
    torch.testing.assert_close((a, b), (x[:2], x[2:]), rtol=0, atol=0)
    da, db = torch.randn_like(a), torch.randn_like(b)
    seed = torch.cat((da, db))
    leaf = x.double().requires_grad_()
    (expected,) = torch.autograd.grad(leaf.split([2, 3]), leaf, (da.double(), db.double()))
    dx = torch.zeros_like(x)
    grad = vtc.autodiff(split, fast_math=True, zeroed_grad_args=("X",))
    kernel = grad[(9,)](
        vtc.Duplicated(x, dx),
        vtc.Const(sizes),
        vtc.DuplicatedNoNeed.from_seed(da),
        vtc.DuplicatedNoNeed.from_seed(db),
        67,
        guard,
    )
    torch.testing.assert_close(dx.double(), expected, rtol=0, atol=0)
    torch.testing.assert_close(torch.cat((da, db)), seed, rtol=0, atol=0)
    print("guard", guard, "read-only", kernel.metadata.vtc_readonly_seeds)


if __name__ == "__main__":
    check(True)
    check(False)
