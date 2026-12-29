"""Expose the upstream store-stride error with a safely oversized allocation."""

from pathlib import Path
import sys

import torch

checkout = Path(__file__).resolve().parents[3] / "generative-recommenders-ref"
sys.path.insert(0, str(checkout))
from generative_recommenders.ops.triton.triton_jagged import jagged_dense_broadcast_add_kernel

x = torch.arange(3 * 8, device="cuda", dtype=torch.float32).view(3, 8)[:, :5]
b = torch.ones(1, 5, device="cuda")
off = torch.tensor([0, 3], device="cuda")
storage = torch.full((3 * 8,), float("nan"), device="cuda")
out = storage[:15].view(3, 5)
jagged_dense_broadcast_add_kernel.fn[(1, 1)](
    off,
    x,
    b,
    out,
    3,
    5,
    x.stride(0),
    b.stride(0),
    out.stride(0),
    BLOCK_N=16,
    BLOCK_D=8,
    num_warps=2,
)
# A correct store should match x + b and preserve the guard after out.
assert not torch.allclose(out, x + b)
assert torch.equal(storage[16:21], x[2] + b[0])
print("Row 2 starts at element 16, expected 10. All writes were inside the guard allocation.")
