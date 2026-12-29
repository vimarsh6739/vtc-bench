"""Observe cancellation in a zero-stride load reversed to one scalar."""

import argparse

import torch
import triton
import triton.language as tl
import vtc


@triton.jit
def fill(value, out, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(value + i * 0)
    tl.store(out + i, x, i < n)


def errors(samples, dtype):
    n = samples.shape[1]
    point = samples.new_zeros((), dtype=dtype)
    reverse = vtc.autodiff(fill, fast_math=True, zeroed_grad_args=("value",))
    actual = []
    for g in samples.to(dtype):
        dvalue = torch.zeros_like(point)
        reverse[(triton.cdiv(n, 1024),)](
            vtc.Duplicated(point, dvalue), vtc.DuplicatedNoNeed.from_seed(g), n, 1024
        )
        actual.append(dvalue)
    target = samples.cpu().double().sum(-1)
    rel = (torch.stack(actual).float().cpu().double() - target).abs() / target.abs()
    print(
        n,
        dtype,
        "max relative error",
        rel.max().item(),
        "above 3e-6",
        int((rel > 3e-6).sum()),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=60)
    args = parser.parse_args()
    torch.manual_seed(42)
    for n in (3017, 16384, 65536):
        samples = torch.randn(args.samples, n, device="cuda", dtype=torch.float32)
        for dtype in (torch.float32, torch.float64):
            errors(samples, dtype)
