"""Check every element and cotangent of a packing operation across the int32 boundary."""

import argparse
from pathlib import Path
import sys
from unittest.mock import patch

import torch
from torch.autograd.graph import get_gradient_edge


def compare(label, views, expected, i):
    for actual, truth in zip(views, expected, strict=True):
        if not torch.equal(actual.double(), truth):
            raise AssertionError(f"{label} differed in sequence {i}")


def check(batch, dtype, split, multi):
    from generative_recommenders.ops.triton import triton_jagged_tensors as j

    torch.manual_seed(42)
    left, right, d = 32768, 10, 512
    max_len = left + right
    sizes = torch.randint(1, right + 1, (batch,), device="cuda")
    offsets = torch.nn.functional.pad(sizes.cumsum(0), (1, 0))
    bounds = offsets.tolist()
    a, b = batch * left, bounds[-1]
    print("shape", (a + b, d), dtype, "elements", (a + b) * d, flush=True)
    inputs = tuple(
        torch.empty(rows, d, device="cuda", dtype=dtype).uniform_(-1, 1).requires_grad_()
        for rows in ((a + b,) if split else (a, b))
    )
    if split:
        op = j.triton_split_2D_jagged_multirow if multi else j.triton_split_2D_jagged
        outputs = op(max_len, *inputs, a, b, left, right, None, offsets)
    elif multi:
        outputs = (j.triton_concat_2D_jagged_multirow(max_len, *inputs, None, offsets, left, right),)
    else:
        outputs = (j.triton_concat_2D_jagged(max_len, *inputs, left, right, None, offsets),)

    def slices(tensors, i):
        start, end = left * i, left * (i + 1)
        lo, hi = bounds[i], bounds[i + 1]
        if len(tensors) == 1:
            return (tensors[0][start + lo : end + hi],)
        return tensors[0][start:end], tensors[1][lo:hi]

    def oracle(i):
        leaves = tuple(x.detach().double().requires_grad_() for x in slices(inputs, i))
        if split:
            return leaves, leaves[0].split([left, bounds[i + 1] - bounds[i]])
        return leaves, (torch.cat(leaves),)

    for i in range(batch):
        compare("forward", slices(outputs, i), oracle(i)[1], i)
    # The large FP32 result occupies over 8 GiB. Keep the graph, then
    # release the checked outputs before allocating the input gradients.
    edges = tuple(get_gradient_edge(t) for t in outputs)
    seeds = tuple(torch.randn_like(t) for t in outputs)
    del outputs
    grads = torch.autograd.grad(edges, inputs, seeds)
    for i in range(batch):
        leaves, ref = oracle(i)
        seed = tuple(s.double() for s in slices(seeds, i))
        expected = torch.autograd.grad(ref, leaves, seed)
        compare("backward", slices(grads, i), expected, i)
    print("exact match for every output and input gradient")
    print("peak allocated GiB", torch.cuda.max_memory_allocated() / 2**30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("concat", "split"))
    parser.add_argument("--batch", type=int, default=130, help="use 2 for a small verification")
    parser.add_argument("--multirow", action="store_true")
    parser.add_argument("--fp32", action="store_true", help="single-row split needs over 40 GiB in FP32")
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "generative-recommenders-vtc"))
    from generative_recommenders.ops.triton import triton_jagged_tensors as tensor

    # The ordinary API dispatches to the multirow kernel on SM100.
    # Pin the same definitions as the runner on every architecture.
    with patch.object(tensor, "is_sm100_plus", return_value=args.multirow):
        check(args.batch, torch.float32 if args.fp32 else torch.bfloat16, args.mode == "split", args.multirow)
