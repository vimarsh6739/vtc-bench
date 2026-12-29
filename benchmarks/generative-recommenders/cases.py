"""Inputs are generated once on CPU per arm. Only the implementation sees CUDA."""

from collections.abc import Callable
from dataclasses import dataclass
from itertools import pairwise

import torch


@dataclass
class Case:
    tensors: dict[str, torch.Tensor]
    forward: Callable
    oracle: Callable
    # An exact permutation can and should match the reference bit for bit.
    exact: bool = False
    active: tuple[str, ...] | None = None


def make_case(op, config, dtype, seed):
    generator = torch.Generator().manual_seed(seed)

    def rand(*shape, precision=dtype):
        return torch.randn(shape, generator=generator).to(precision)

    if op == "jagged-reverse":
        from generative_recommenders.ops.triton.triton_jagged_reverse import triton_jagged_reverse

        ends = (0, 9, 9, 73, 1025)
        n = ends[-1] + (3 if config == "padded" else 0)
        tensors = dict(values=rand(n, 65), offsets=torch.tensor(ends))

        def reverse(values, offsets):
            parts = [values[a:b].flip(0) for a, b in pairwise(offsets.tolist())]
            return torch.cat(parts + [values[ends[-1] :] * 0])

        return Case(tensors, triton_jagged_reverse, reverse, exact=True)

    if op == "broadcast-add":
        from generative_recommenders.ops.triton.triton_jagged import triton_jagged_dense_broadcast_add

        lengths = torch.tensor([73, 0, 71, 3, 7, 107, 5, 24])
        offsets = torch.cat((torch.zeros(1, dtype=torch.long), lengths.cumsum(0)))
        tensors = dict(offsets=offsets, x=rand(int(offsets[-1]), 79), b=rand(len(lengths), 79))
        size = int(lengths.max())
        return Case(
            tensors,
            lambda off, x, b: triton_jagged_dense_broadcast_add(size, off, x, b),
            lambda off, x, b: x + b.repeat_interleave(off.diff(), dim=0),
        )

    if "concat" in op or "split" in op:
        from packing import packing

        return packing(op, config, rand, Case)

    raise KeyError(op)
