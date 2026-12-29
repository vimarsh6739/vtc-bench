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

    if op == "position":
        from generative_recommenders.ops.triton.triton_position import (
            triton_add_timestamp_positional_embeddings,
        )

        lengths = torch.tensor([55, 72, 13, 0, 38, 4, 77])
        offsets = torch.cat([lengths.new_zeros(1), lengths.cumsum(0)])
        targets = torch.tensor([4, 10, 3, 0, 5, 1, 8])
        count, width = int(offsets[-1]), 79
        contextual, max_rows = 2, int(lengths.max())
        interleaved = config == "interleaved"
        multi = config != "no-targets"
        fn = "sqrt" if config == "sqrt" else "log"
        tensors = dict(
            x=rand(count, width),
            p=rand(33, width, precision=torch.float32),
            t=rand(9, width, precision=torch.float32),
            times=torch.arange(count) * 97,
            lengths=lengths,
            offsets=offsets,
            targets=targets,
        )

        def position(x, p, t, times, lengths, offsets, targets):
            return triton_add_timestamp_positional_embeddings(
                x,
                offsets,
                p,
                t,
                times,
                max_rows,
                contextual,
                lengths,
                targets if multi else None,
                interleaved,
                fn,
            )

        def position_ref(x, p, t, times, lengths, offsets, targets):
            parts = []
            for i, (start, end) in enumerate(pairwise(offsets.tolist())):
                if start == end:
                    continue
                high = int(lengths[i]) - (int(targets[i]) * (2 if interleaved else 1) if multi else 0)
                j = torch.arange(end - start)
                pos = (high - j).clamp_min(0) + contextual
                pos = torch.where(j < contextual, j, pos.clamp_max(len(p) - 1))
                age = (times[end - 1] - times[start:end]).double().clamp_min(1e-6) / 60
                idx = (age.log() if fn == "log" else age.sqrt()).long().clamp(0, len(t) - 1)
                parts.append(x[start:end] + p[pos] + t[idx])
            return torch.cat(parts)

        return Case(tensors, position, position_ref)

    if "concat" in op or "split" in op:
        from packing import packing

        return packing(op, config, rand, Case)

    raise KeyError(op)
