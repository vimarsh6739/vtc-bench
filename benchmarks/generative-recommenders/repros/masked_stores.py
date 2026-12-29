"""Compare cotangent storage for a partitioned write and a single masked write."""

import torch
import triton
import triton.language as tl
import vtc


@triton.jit
def join(A, B, Out, cut, n, MULTIPLE: tl.constexpr):
    i = tl.program_id(0) * 128 + tl.arange(0, 128)
    left = (i < cut) & (i < n)
    right = (i >= cut) & (i < n)
    a = tl.load(A + i, left, 0.0)
    b = tl.load(B + i - cut, right, 0.0)
    if MULTIPLE:
        tl.store(Out + i, a, left)
        tl.store(Out + i, b, right)
    else:
        tl.store(Out + i, tl.where(left, a, b), i < n)


if __name__ == "__main__":
    torch.manual_seed(42)
    a, b = [torch.randn(n, device="cuda", requires_grad=True) for n in (153, 77)]
    reference = torch.cat([a.double(), b.double()])
    seed = torch.randn_like(reference, dtype=a.dtype)
    saved = seed.clone()
    expected = torch.autograd.grad(reference, (a, b), seed.double())
    vjp = vtc.autodiff(join, fast_math=True, zeroed_grad_args=("A", "B"))
    for multiple in (True, False):
        da, db = torch.zeros_like(a), torch.zeros_like(b)
        kernel = vjp[(2,)](
            vtc.Duplicated(a, da),
            vtc.Duplicated(b, db),
            vtc.DuplicatedNoNeed.from_seed(seed),
            a.numel(),
            seed.numel(),
            MULTIPLE=multiple,
        )
        torch.testing.assert_close((da, db), expected, rtol=0, atol=0)
        torch.testing.assert_close(seed, saved, rtol=0, atol=0)
        print(
            "multiple stores", multiple, "read-only seeds", getattr(kernel.metadata, "vtc_readonly_seeds", ())
        )
