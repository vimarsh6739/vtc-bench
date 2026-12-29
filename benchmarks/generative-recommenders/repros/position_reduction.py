"""Isolate the reference table-gradient accumulator with one repeated row."""

from pathlib import Path
import sys

import torch


def gather_vjp(dtype, large):
    # In the sequence dtype, large + 1 is exactly halfway between adjacent
    # numbers. The full table is FP32 and can represent every partial sum.
    seed = torch.zeros(32, 16, dtype=dtype)
    seed[0], seed[1], seed[2] = large, 1, -large
    idx = torch.zeros(32, dtype=torch.long)
    weight = torch.zeros(1, 16, dtype=torch.float64, requires_grad=True)
    (expected,) = torch.autograd.grad(weight[idx], weight, seed.double())
    for inputs in (seed, seed.float()):
        grad = torch.zeros(1, 16, device="cuda", dtype=torch.float32)
        _add_embeddings_bwd_kernel.fn[(1,)](
            In=inputs.cuda(),
            KeyInds=idx.int().cuda(),
            ValueInds=torch.arange(len(idx), device="cuda"),
            Out=grad,
            AUTOTUNE_MAX_SEQ_LEN=32,
            AUTOTUNE_B=1,
            D=16,
            jagged_size=len(idx),
            stride_in=16,
            stride_on=16,
            BLOCK_D=16,
            BLOCK=32,
            num_warps=2,
            num_stages=2,
        )
        print(dtype, "with", inputs.dtype, "partials", float(grad[0, 0]), "vs FP64", float(expected[0, 0]))
        if inputs.dtype == torch.float32:
            torch.testing.assert_close(grad.cpu(), expected.float(), atol=0, rtol=0)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "generative-recommenders-ref"))
    from generative_recommenders.ops.triton.triton_position import _add_embeddings_bwd_kernel

    gather_vjp(torch.bfloat16, 256)
    gather_vjp(torch.float16, 2048)
