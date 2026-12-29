"""Isolate a barrier between a scratch accumulator and its consumers."""

import argparse

import torch
import triton
import triton.language as tl
import vtc


@triton.jit
def scatter(x, idx, src, work, y, BLOCK: tl.constexpr):
    col = tl.arange(0, BLOCK)
    offsets = tl.program_id(0) * BLOCK + col
    tl.store(work + offsets, tl.load(x + offsets))
    tl.debug_barrier()
    address = tl.program_id(0) * BLOCK + tl.load(idx + offsets)
    tl.atomic_add(work + address, tl.load(src + offsets), sem="relaxed")
    tl.debug_barrier()
    tl.store(y + offsets, tl.load(work + offsets))


def reproduce(warps):
    torch.manual_seed(42)
    rows, width = 128, 256
    x = torch.randn(rows, width, device="cuda")
    src = torch.randn_like(x)
    idx = torch.arange(width, device=x.device).remainder(width // 4).repeat(rows, 1)
    work = torch.empty_like(x)
    y = torch.empty_like(x)
    scatter[(rows,)](x, idx, src, work, y, width, num_warps=warps)
    a = x.cpu().double().requires_grad_()
    b = src.cpu().double().requires_grad_()
    target = a.scatter_add(1, idx.cpu(), b)
    torch.testing.assert_close(y.cpu(), target.float(), atol=2e-6, rtol=2e-6)
    reverse = vtc.autodiff(scatter, fast_math=True, zeroed_grad_args=("x", "src"))
    for _ in range(10):
        g = torch.randn_like(y)
        dx, ds = torch.zeros_like(x), torch.zeros_like(src)
        reverse[(rows,)](
            vtc.Duplicated(x, dx),
            vtc.Const(idx),
            vtc.Duplicated(src, ds),
            vtc.Duplicated(torch.zeros_like(x), torch.zeros_like(x)),
            vtc.DuplicatedNoNeed.from_seed(g),
            width,
            num_warps=warps,
        )
        ex, es = torch.autograd.grad(
            target, (a, b), g.cpu().double(), retain_graph=True
        )
        for name, got, expected in (("dx", dx, ex), ("dsrc", ds, es)):
            mismatches = (got.cpu() != expected.float()).sum().item()
            if mismatches:
                raise AssertionError(
                    f"{name} wrong in {mismatches} of {got.numel()} elements with {warps} warps"
                )
    print(f"Ten seeds matched FP64 for both derivatives with {warps} warp(s)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warps", type=int, choices=(1, 4), default=4)
    reproduce(parser.parse_args().warps)
