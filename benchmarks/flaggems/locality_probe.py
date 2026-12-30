"""Reproduce a Triton thread locality failure on a channel affine pullback."""

import argparse

import torch
import triton
import triton.language as tl
import vtc


@triton.jit
def channel_affine(x, w, b, y, width: tl.constexpr, block: tl.constexpr):
    c = tl.program_id(0)
    weight = tl.load(w + c)
    bias = tl.load(b + c)
    rows = tl.arange(0, 4)[:, None]
    for step in range(width // block):
        cols = step * block + tl.arange(0, block)[None, :]
        i = (rows * 8 + c) * width + cols
        tl.store(y + i, weight * tl.load(x + i) + bias)


def check(block):
    torch.manual_seed(42)
    x = torch.randn((4, 8, 8192), device="cuda")
    seed = torch.randn_like(x)
    points = (x, torch.randn(8, device="cuda"), torch.randn(8, device="cuda"))
    grads = tuple(torch.zeros_like(t) for t in points)
    reverse = vtc.autodiff(
        channel_affine, fast_math=True, zeroed_grad_args=("x", "w", "b")
    )
    reverse[(8,)](
        *(vtc.Duplicated(t, g) for t, g in zip(points, grads)),
        vtc.DuplicatedNoNeed.from_seed(seed),
        x.shape[-1],
        block,
        num_warps=8,
        num_stages=2,
    )
    refs = tuple(t.double().requires_grad_() for t in points)
    result = refs[0] * refs[1][:, None] + refs[2][:, None]
    for actual, expected in zip(
        grads, torch.autograd.grad(result, refs, seed.double())
    ):
        error = (actual.double() - expected).abs()
        assert error.norm() <= 3e-6 * expected.norm()
        assert error.max() <= 1e-5 * expected.abs().max()
    print(f"PASS block={block}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--block-n", choices=(1024, 2048, 4096), type=int, default=2048)
    check(parser.parse_args().block_n)
