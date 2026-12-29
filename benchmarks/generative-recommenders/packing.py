"""Jagged permutation cases. Shape arithmetic uses CPU lengths only."""

import torch


def packing(op, config, rand, case):
    from generative_recommenders.ops.triton import triton_jagged as legacy
    from generative_recommenders.ops.triton import triton_jagged_tensors as tensor

    multi = op.endswith("-multi")
    lb = op.endswith("-lb")
    legacy.set_split_concat_2d_jagged_multirow_kernel(multi)
    legacy.set_split_concat_2d_jagged_lb_kernel(lb)
    prefix = 2 if "prefix" in op or config == "prefix" else 0
    replace = config == "replace"
    skip = config == "skip-left"
    left = [33, 7, 0, 79, 16, 118]
    right = [9, 7, 0, 12, 5, 68] if replace else [9, 13, 4, 16, 5, 68]
    if config == "tile-search":
        left, right = [1017, 1300, 1450], [1147, 1464, 1128]
    dense = config == "dense"
    if dense:
        left = [17] * len(right)
    n, m = sum(left), sum(right)
    width = 32 if config == "tile-search" else 67
    maximum = max(left) + max(right)
    offsets = dict(oa=torch.tensor([0, *left]).cumsum(0), ob=torch.tensor([0, *right]).cumsum(0))
    tensor_api = op.startswith("tensor-")
    max_a = left[0] if dense else None

    def concat(a, b, oa, ob):
        if dense:
            oa = None
        if tensor_api:
            if multi:
                return tensor.triton_concat_2D_jagged_multirow(maximum, a, b, oa, ob, max_a, None)
            return tensor.triton_concat_2D_jagged(maximum, a, b, max_a, None, oa, ob, prefix)
        return legacy.triton_concat_2D_jagged(maximum, a, b, oa, ob, replace, prefix)

    def concat_ref(a, b, oa, ob):
        parts = []
        for x, y in zip(a.reshape(-1, width).split(left), b.split(right), strict=True):
            if replace:
                parts.extend((x[: len(x) - len(y)], y))
            else:
                parts.extend((y[:prefix], x, y[prefix:]))
        return torch.cat(parts)

    def split(values, oa, ob):
        if dense:
            oa = None
        if tensor_api:
            if multi:
                return tensor.triton_split_2D_jagged_multirow(
                    maximum, values, n, m, max_a, None, oa, ob, skip
                )
            return tensor.triton_split_2D_jagged(maximum, values, n, m, max_a, None, oa, ob, prefix)
        if op == "helion-split":
            return legacy.helion_split_2D_jagged(values, maximum, oa, ob, skip_left=skip)
        return legacy.triton_split_2D_jagged(
            values,
            maximum,
            oa,
            ob,
            max_a or 0,
            prefix,
            n,
            m,
            skip_left=skip,
        )

    def split_ref(values, oa, ob):
        a, b = [], []
        start = 0
        for na, nb in zip(left, right, strict=True):
            end = start + na + nb
            a.append(values[start + prefix : start + prefix + na])
            b.extend((values[start : start + prefix], values[start + prefix + na : end]))
            start = end
        lhs = torch.cat(a)
        if dense and not tensor_api:
            lhs = lhs.view(len(left), left[0], width)
        return (lhs[:0] if skip else lhs), torch.cat(b)

    if "concat" in op:
        a = rand(n, width)
        if dense and not tensor_api:
            a = a.view(len(left), left[0], width)
        return case(dict(a=a, b=rand(m, width), **offsets), concat, concat_ref, exact=True)
    return case(dict(values=rand(n + m, width), **offsets), split, split_ref, exact=True)
