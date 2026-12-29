"""Isolate target diagonal overlap with real 32 x 64 and 32 x 32 forward tiles."""

import argparse
from pathlib import Path
import sys

import torch
from triton.tools.tensor_descriptor import TensorDescriptor


def run(hstu, block_n):
    dim, n, history, window = 16, 128, 48, 11
    x = torch.ones((n, 1, dim), dtype=torch.float32, device="cuda")
    out = torch.empty_like(x)
    offsets = torch.tensor([0, n], device="cuda")
    targets = torch.tensor([n - history], device="cuda")
    q = TensorDescriptor(x, [n, dim], [dim, 1], [32, dim])
    kv = TensorDescriptor(x, [n, dim], [dim, 1], [block_n, dim])
    hstu._hstu_attn_fwd.fn[(4, 1)](
        q,
        kv,
        kv,
        None,
        None,
        offsets,
        targets,
        out,
        dim,
        dim,
        dim,
        dim,
        dim,
        dim,
        dim,
        dim,
        1.0 / dim,
        1,
        1,
        1,
        n,
        n,
        dim,
        dim,
        0,
        0,
        window,
        HAS_MULTIPLE_TARGETS=True,
        IS_DELTA_Q=False,
        ALLOW_TF32=False,
        BLOCK_D_Q=dim,
        BLOCK_D_V=dim,
        BLOCK_M=32,
        BLOCK_N=block_n,
        USE_TLX=False,
        NUM_BUFFERS=1,
        NUM_MMA_WARPS_PER_GROUP=1,
        NUM_MMA_GROUPS=1,
        HAS_CONTEXTUAL_SEQ_LEN=False,
        HAS_MAX_ATTN_LEN=True,
        HAS_SORT_BY_LENGTH_INDICES=False,
        ENABLE_TMA=True,
        TMA_DESC_SIZE=128,
        min_full_attn_seq_len=0,
        HAS_MIN_FULL_ATTN_SEQ_LEN=False,
        num_warps=4,
        num_stages=2,
    )
    # All scores before SiLU equal one. Count the visible keys by
    # dividing out the common factor. Each target sees 11 history keys
    # and exactly one diagonal key, regardless of the tiling.
    counts = out.cpu().double() * n / torch.nn.functional.silu(torch.tensor(1.0, dtype=torch.double))
    expected = (torch.arange(n, dtype=torch.double) + 1).clamp_max(window + 1)
    bad = (counts[:, 0, 0] - expected).abs() > 1e-5
    print(
        "BLOCK_N",
        block_n,
        "bad rows",
        bad.nonzero().flatten().tolist(),
        "counts",
        counts[bad, 0, 0].tolist(),
        flush=True,
    )
    return torch.allclose(counts, expected[:, None, None].expand_as(counts), atol=1e-5, rtol=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=("ref", "vtc"))
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / f"generative-recommenders-{args.arm}"))
    from generative_recommenders.ops.triton import triton_hstu_attention as hstu

    if not all([run(hstu, 32), run(hstu, 64)]):
        raise SystemExit(1)
