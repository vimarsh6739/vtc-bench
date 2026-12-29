"""Isolate tape bounds, repeated tile contributions and reverse shared memory."""

import argparse

import torch
import triton
import triton.language as tl
import vtc


@triton.jit
def tiled(X, W, Y, Z, m, n, k, K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, INDEXED: tl.constexpr):
    row = tl.program_id(0) * BM + tl.arange(0, BM)
    col = tl.program_id(1) * BN + tl.arange(0, BN)
    r = tl.arange(0, 32)
    xp = X + row[:, None] * k + r[None, :]
    wp = W + r[:, None] * n + col[None, :]
    acc = tl.zeros((BM, BN), tl.float32)
    for start in range(0, k if K is None else K, 32):
        x = tl.load(xp + start if INDEXED else xp, (row[:, None] < m) & (start + r[None, :] < k), 0)
        w = tl.load(
            wp + start.to(tl.int64) * n if INDEXED else wp, (start + r[:, None] < k) & (col[None, :] < n), 0
        )
        acc += tl.dot(x, w, allow_tf32=False)
        if not INDEXED:
            xp += 32
            wp += 32 * n
    bias = tl.load(Y + col, col < n, 0)
    tl.store(
        Z + row[:, None] * n + col[None, :], acc + bias[None, :], (row[:, None] < m) & (col[None, :] < n)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("runtime", "large", "bf16", "static"))
    parser.add_argument("--k", type=int, default=99)
    parser.add_argument(
        "--indexed", action="store_true", help="index from the bases instead of carrying pointers"
    )
    args = parser.parse_args()
    mode = args.mode
    torch.manual_seed(42)
    m, n, k = 224, 147, args.k
    bm, bn = (128, 256) if mode == "large" else (64, 64)
    dtype = torch.bfloat16 if mode == "bf16" else torch.float32
    x, w, y = [torch.randn(s, device="cuda", dtype=dtype).requires_grad_() for s in [(m, k), (k, n), (n,)]]
    seed = torch.randn(m, n, device="cuda", dtype=dtype)
    refs = torch.autograd.grad(x.double() @ w.double() + y.double(), (x, w, y), seed.double())
    dx, dw, dy = [torch.zeros_like(t) for t in (x, w, y)]
    vjp = vtc.autodiff(tiled, fast_math=True, zeroed_grad_args=("X", "W", "Y"))
    kernel = vjp[(triton.cdiv(m, bm), triton.cdiv(n, bn))](
        vtc.Duplicated(x, dx),
        vtc.Duplicated(w, dw),
        vtc.Duplicated(y, dy),
        vtc.DuplicatedNoNeed.from_seed(seed),
        m,
        n,
        k,
        K=None if mode == "runtime" else k,
        BM=bm,
        BN=bn,
        INDEXED=args.indexed,
        num_warps=4,
        num_stages=3,
    )
    print(kernel.name, "scratch bytes/program", kernel.metadata.global_scratch_size)
    for name, value, ref in zip(("dx", "dw", "dy"), (dx, dw, dy), refs, strict=True):
        print(name, "max abs", (value - ref).abs().max().item())
        if mode != "bf16":
            torch.testing.assert_close(value, ref, rtol=1e-5, atol=2e-5)
