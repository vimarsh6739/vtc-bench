"""Replay the two masked products and output gate of a narrow SSD scan."""

import argparse

import torch
import triton
import triton.language as tl
import vtc


@triton.jit
def scan(CB, X, T, A, C, S, D, Z, Y, rows, width, M: tl.constexpr, N: tl.constexpr, PROMOTE: tl.constexpr):
    i = tl.program_id(0) * M + tl.arange(0, M)
    j = tl.arange(0, N)
    k = tl.arange(0, 64)
    r = tl.arange(0, 32)
    a = tl.load(A + i, i < rows, 0.0)
    c = tl.load(C + i[:, None] * 32 + r[None, :], i[:, None] < rows, 0.0)
    s = tl.load(S + j[None, :] * 32 + r[:, None], j[None, :] < width, 0.0)
    if PROMOTE:
        acc = tl.dot(c.to(tl.float32), s.to(tl.float32), input_precision="ieee")
    else:
        acc = tl.dot(c, s)
    acc *= tl.exp(a)[:, None]
    cb = tl.load(CB + i[:, None] * rows + k[None, :], i[:, None] < rows, 0.0)
    ak = tl.load(A + k)
    dt = tl.load(T + k)
    w = cb.to(tl.float32) * tl.exp(tl.minimum(a[:, None] - ak[None, :], 0.0)) * dt[None, :]
    w = tl.where(i[:, None] >= k[None, :], w, 0.0)
    x = tl.load(X + k[:, None] * width + j[None, :], j[None, :] < width, 0.0)
    w = w.to(x.dtype)
    if PROMOTE:
        acc += tl.dot(w.to(tl.float32), x.to(tl.float32), input_precision="ieee")
    else:
        acc += tl.dot(w, x)
    idx = i[:, None] * width + j[None, :]
    mask = (i[:, None] < rows) & (j[None, :] < width)
    d = tl.load(D + j, j < width, 0.0)
    acc += tl.load(X + idx, mask, 0.0).to(tl.float32) * d[None, :]
    z = tl.load(Z + idx, mask, 0.0).to(tl.float32)
    tl.store(Y + idx, acc * z * tl.sigmoid(z), mask)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--small", action="store_true")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument(
        "--promote", action="store_true", help="retain operand rounding and use IEEE FP32 dots"
    )
    args = parser.parse_args()
    dtype = torch.bfloat16 if args.bf16 else torch.float16
    torch.manual_seed(42)

    def rand(*shape):
        return torch.randn(*shape, device="cuda", dtype=dtype)

    values = (
        rand(64, 64),
        rand(64, 32),
        torch.rand(64, device="cuda"),
        -torch.rand(64, device="cuda").cumsum(0) / 10,
        rand(64, 32),
        rand(32, 32),
        torch.randn(32, device="cuda"),
        rand(64, 32),
    )
    grads = [torch.zeros_like(v, dtype=torch.float32) for v in values]
    seed = rand(64, 32)
    rev = vtc.autodiff(scan, fast_math=True, zeroed_grad_args=("CB", "X", "T", "A", "C", "S", "D", "Z"))
    m, n = (32, 32) if args.small else (128, 256)
    props = torch.cuda.get_device_properties(seed.device)
    print(
        f"{props.name}, {props.shared_memory_per_block_optin} bytes/block, tile {m}x{n}x64, {dtype}",
        flush=True,
    )
    rev[(triton.cdiv(64, m),)](
        *(vtc.Duplicated(v, g) for v, g in zip(values, grads, strict=True)),
        vtc.DuplicatedNoNeed.from_seed(seed),
        64,
        32,
        m,
        n,
        args.promote,
        num_warps=8,
        num_stages=3,
    )
    leaves = [v.double().requires_grad_() for v in values]
    cb, x, dt, a, c, s, d, z = leaves
    scores = (cb * (a[:, None] - a[None, :]).exp() * dt).tril()
    ref = (c @ s.T * a.exp()[:, None] + scores @ x + x * d) * torch.nn.functional.silu(z)
    target = torch.autograd.grad(ref, leaves, seed.double())
    l2, peak = (0.015, 0.04) if args.bf16 else (0.003, 0.008)
    for actual, want in zip(grads, target, strict=True):
        diff = (actual.double() - want).abs()
        assert diff.norm() <= l2 * want.norm()
        assert diff.max() <= peak * want.abs().max()


if __name__ == "__main__":
    main()
