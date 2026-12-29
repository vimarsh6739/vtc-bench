"""Validate the jagged 130 x 32768 x 512 grid against FP64 per-sequence autograd."""

import argparse
from pathlib import Path
import sys

import torch

from storage_checks import check, deviations


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=130, help="use 2 for a small verification")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--contiguous", action="store_true")
    args = parser.parse_args()
    path = Path(__file__).resolve()
    sys.path[:0] = [str(path.parents[1]), str(path.parents[3] / "generative-recommenders-vtc")]
    from generative_recommenders.ops.triton.triton_jagged import triton_jagged_dense_bmm_add

    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    batch, length, d = args.batch, 32768, 512
    dtype = torch.bfloat16 if args.bf16 else torch.float32
    sizes = torch.randint(length + 1, (batch,), device="cuda")
    offsets = torch.nn.functional.pad(sizes.cumsum(0), (1, 0))
    bounds = offsets.tolist()
    print("batch", batch, "rows", bounds[-1], "dtype", dtype, "contiguous", args.contiguous, flush=True)
    x, w, b = [
        torch.empty(s, dtype=dtype, device="cuda").uniform_(-1, 1).requires_grad_()
        for s in [(bounds[-1], d), (batch, d, d), (batch, d)]
    ]
    if not args.contiguous:
        w = w.detach().mT.contiguous().mT.requires_grad_()
    y = triton_jagged_dense_bmm_add(length, offsets, x, w, b)
    seed = torch.randn_like(y).mul_(0.01)
    dx, dw, db = torch.autograd.grad(y, (x, w, b), seed)
    stats = {label: [] for label in ("y", "dx", "dw", "db")}
    for i, (lo, hi) in enumerate(zip(bounds[:-1], bounds[1:], strict=True)):
        leaves = [a.detach().double().requires_grad_() for a in (x[lo:hi], w[i], b[i])]
        xx, ww, bb = leaves
        ref = xx @ ww + bb
        grads = torch.autograd.grad(ref, leaves, seed[lo:hi].double())
        for label, actual, truth in zip(
            stats, (y[lo:hi], dx[lo:hi], dw[i], db[i]), (ref, *grads), strict=True
        ):
            if actual.numel():
                stats[label].append(deviations(actual, truth))
    passed = [check(label, dtype, parts) for label, parts in stats.items()]
    print("peak allocated GiB", torch.cuda.max_memory_allocated() / 2**30)
    if not all(passed):
        raise SystemExit(1)
