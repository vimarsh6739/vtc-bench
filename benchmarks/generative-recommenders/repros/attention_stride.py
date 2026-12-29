"""Compare TMA attention on a packed UVQK view with independent FP64 attention."""

import argparse
from pathlib import Path
import sys

import torch

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=("ref", "vtc"))
    args = parser.parse_args()
    path = Path(__file__).resolve()
    sys.path.insert(0, str(path.parents[3] / f"generative-recommenders-{args.arm}"))
    from generative_recommenders.ops.triton.triton_hstu_attention import triton_hstu_mha

    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    lengths, heads, dim, n = (57, 0, 16, 85), 2, 32, 92
    offsets = torch.tensor([0, *lengths], device="cuda").cumsum(0)
    q, k, v = (torch.randn(sum(lengths), heads, d) for d in (dim, dim, 16))
    width = heads * v.size(-1)
    packed = torch.cat([v.flatten(1), v.flatten(1), q.flatten(1), k.flatten(1)], dim=1).cuda()
    _, vp, qp, kp = packed.split([width, width, heads * dim, heads * dim], dim=1)
    views = [a.view_as(b) for a, b in zip((qp, kp, vp), (q, k, v), strict=True)]
    parts = []
    for a, b, c in zip(
        q.double().split(lengths), k.double().split(lengths), v.double().split(lengths), strict=True
    ):
        scores = torch.einsum("ihd,jhd->hij", a, b) * dim**-0.5
        weights = torch.nn.functional.silu(scores).tril() / n
        parts.append(torch.einsum("hij,jhd->ihd", weights, c))
    ref = torch.cat(parts)
    for label, tensors in (("contiguous", [y.contiguous() for y in views]), ("packed", views)):
        out = triton_hstu_mha(n, dim**-0.5, *tensors, offsets, enable_tma=True)
        rel = (out.double().cpu() - ref).norm() / ref.norm()
        print(
            f"{args.arm} {label} row strides {[x.stride(0) for x in tensors]} relative L2 {rel.item():.5g}",
            flush=True,
        )
        if not rel <= 1e-5:
            raise SystemExit(1)
