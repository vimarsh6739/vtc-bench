"""Compare shared memory needs of a tiled dot and its joint reverse."""

import argparse

import torch
import triton
import triton.language as tl
import vtc


@triton.jit
def product(a, b, c, m, n, k, T: tl.constexpr, bounded: tl.constexpr):
    r = tl.arange(0, T)
    col = tl.arange(0, T)
    total = tl.full((T, T), 0.0, tl.float32)
    end = tl.minimum(k, 32) if bounded else k
    for start in range(0, end, 32):
        p = start + tl.arange(0, 32)
        x = tl.load(
            a + (r % m)[:, None] * k + p[None, :], mask=p[None, :] < k, other=0.0
        )
        y = tl.load(
            b + p[:, None] * n + (col % n)[None, :], mask=p[:, None] < k, other=0.0
        )
        total += tl.dot(x, y, input_precision="ieee")
    tl.store(
        c + r[:, None] * n + col[None, :],
        total,
        mask=(r < m)[:, None] & (col < n)[None, :],
    )


def run(tile, bounded):
    torch.manual_seed(42)
    m, n, k = 11, 19, 21
    x = torch.randn(m, k, device="cuda")
    y = torch.randn(k, n, device="cuda")
    z = x.new_empty((m, n))
    g = torch.randn_like(z)
    dx, dy = torch.zeros_like(x), torch.zeros_like(y)
    cfg = dict(num_warps=8, num_stages=4) if tile == 128 else {}
    compiled = product[(1,)](x, y, z, m, n, k, tile, bounded, **cfg)
    a, b = [t.cpu().double().requires_grad_() for t in (x, y)]
    gold = a @ b
    torch.testing.assert_close(z.cpu(), gold.float(), rtol=3e-6, atol=3e-6)
    print("Forward shared bytes", compiled.metadata.shared, flush=True)
    reverse = vtc.autodiff(product, zeroed_grad_args=("a", "b"), fast_math=True)
    reverse[(1,)](
        vtc.Duplicated(x, dx),
        vtc.Duplicated(y, dy),
        vtc.DuplicatedNoNeed.from_seed(g),
        m,
        n,
        k,
        tile,
        bounded,
        **cfg,
    )
    refs = torch.autograd.grad(gold, (a, b), g.cpu().double())
    for d, expected in zip((dx, dy), refs):
        torch.testing.assert_close(d.cpu(), expected.float(), rtol=3e-6, atol=3e-6)
    print("Both gradients passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tile", type=int, choices=(32, 128))
    parser.add_argument("--unbounded", action="store_true")
    args = parser.parse_args()
    run(args.tile, not args.unbounded)
