"""Width information for an indexed load in a payload loop."""

import argparse

import torch
import triton
import triton.language as tl
import vtc


@triton.jit
def gather(x, idx, y, n, d, width, stride, WIDTH: tl.constexpr):
    i = tl.program_id(0) * 32 + tl.arange(0, 32)
    row = tl.load(idx + i, i < n, other=0)
    upper = WIDTH if WIDTH else d
    for base in range(0, upper, 32):
        j = base + tl.arange(0, 32)
        mask = (i[:, None] < n) & (j[None, :] < d)
        lin = tl.zeros([32], tl.int64)
        rem = j.to(tl.int64)
        lin += (rem % width) * stride
        src = row[:, None] * d + lin[None, :]
        v = tl.load(x + src, mask, other=0.0)
        tl.store(y + i[:, None] * d + j[None, :], v, mask)


def run(static):
    torch.manual_seed(42)
    n, d = 71, 37
    point = torch.randn(31, d, device="cuda")
    idx = torch.arange(n, device="cuda") % 31
    seed = torch.randn(n, d, device="cuda")
    dx = torch.zeros_like(point)
    out = torch.empty_like(seed)
    args = (n, d, d, 1, d if static else 0)
    grid = (triton.cdiv(n, 32),)
    gather[grid](point, idx, out, *args)
    ref = point.cpu().requires_grad_()
    actual = ref[idx.cpu()]
    torch.testing.assert_close(out.cpu(), actual)
    (want,) = torch.autograd.grad(actual, ref, seed.cpu())
    rev = vtc.autodiff(gather, fast_math=True, zeroed_grad_args=("x",))
    rev[grid](
        vtc.Duplicated(point, dx),
        vtc.Const(idx),
        vtc.DuplicatedNoNeed.from_seed(seed),
        *args,
    )
    torch.testing.assert_close(dx.cpu(), want, rtol=3e-6, atol=2e-6)
    print("passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["dynamic", "static"])
    run(parser.parse_args().mode == "static")
