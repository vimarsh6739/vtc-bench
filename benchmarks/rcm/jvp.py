"""One rCM dense or block-sparse attention launch."""

import ast
from types import ModuleType
import sys

import torch
import triton
import triton.language as tl

from common import Case, attention_reference, output


def load_forward(path):
    # The training module eagerly imports flash-attn's backward extension.
    # Compile the two original decorated definitions and config lists unchanged.
    tree = ast.parse(path.read_text())
    tree.body = [
        node
        for node in tree.body
        if (isinstance(node, ast.FunctionDef) and node.name in {"_attn_fwd", "_attn_fwd_magi"})
        or (
            isinstance(node, ast.Assign)
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id in {"configs", "_magi_configs"}
        )
    ]
    module = ModuleType("_rcm_forward")
    module.__file__ = str(path)
    module.triton, module.tl = triton, tl
    sys.modules[module.__name__] = module
    exec(compile(tree, str(path), "exec"), vars(module))
    return module


def block_mask(frame, blocks, tile):
    # Each frame sees the sink (frame 0), itself, and its predecessor.
    # Nonaligned frame boundaries put two disjoint tasks on a shared Q tile.
    q_ranges, k_ranges, indptr, groups, tiles = [], [], [0], [], []
    for i in range(blocks):
        lo, hi = i * frame, (i + 1) * frame
        q_ranges.append((lo, hi))
        if i <= 2:
            k_ranges.append((0, hi))
        else:
            k_ranges.extend([(0, frame), (lo - frame, hi)])
        indptr.append(len(k_ranges))
        for t in range(lo // tile, triton.cdiv(hi, tile)):
            groups.append(i)
            tiles.append(t)
    descriptors = tuple(
        torch.tensor(a, dtype=torch.int32, device="cuda") for a in (q_ranges, k_ranges, indptr, groups, tiles)
    )
    ids = torch.arange(blocks * frame) // frame
    distance = ids[:, None] - ids[None, :]
    allowed = (ids[None, :] == 0) | ((distance >= 0) & (distance <= 1))
    return descriptors, allowed


def make_case(root, op, generated, *, autotune=False):
    kernels = load_forward(root / "rcm/utils/flash_attention_jvp_triton.py")
    sparse, cross = op == "wan-sparse", op == "wan-cross"
    b, h, d = 1, 2, 64
    length = 5 * 83 if sparse else 999
    kv_length = 257 if cross else length
    dtype, scale = torch.float16, d**-0.5
    q, dq = torch.randn(2, b, h, length, d, device="cuda", dtype=dtype) * 0.5
    k, v, dk, dv = torch.randn(4, b, h, kv_length, d, device="cuda", dtype=dtype) * 0.5
    if cross:
        dk.zero_()
        dv.zero_()
    y, dy = output(*q.shape, dtype=dtype), output(*q.shape, dtype=dtype)
    lse = output(b, h, length)
    params = dict(B=b, H=h, SEQ_LEN_Q=length, SEQ_LEN_KV=kv_length, HEAD_DIM_QK=d, HEAD_DIM_V=d)
    if sparse:
        params["BLOCK_M"] = 64
        desc, mask = block_mask(83, 5, params["BLOCK_M"])
        grid = (desc[-1].numel(), b * h, 1)
        original = kernels._attn_fwd_magi
    else:
        desc, mask = (), None

        def grid(meta):
            return (triton.cdiv(length, meta["BLOCK_M"]), b * h, 1)

        original = kernels._attn_fwd

    if not autotune:
        fixed = next(
            c
            for c in original.configs
            if c.kwargs.get("BLOCK_M", 64) == 64
            and c.kwargs["BLOCK_N"] == 32
            and c.num_warps == 4
            and c.num_stages == 3
        )
        original = triton.autotune(configs=[fixed], key=original.keys)(original.fn)
    if generated:
        from rcm.utils.flash_attention_vtc import make_jvp

        differentiated = make_jvp(original, q_only=cross)

    inputs = q, k, v, dq, dk, dv
    args = *inputs, scale, lse, y, dy, *q.stride(), *k.stride(), *v.stride(), *y.stride(), *desc

    def launch():
        if generated:
            return differentiated(grid, *args, **params)
        return original[grid](*args, **params)

    ref, dref, normalizer, _ = attention_reference(*inputs, scale, mask)
    return Case(
        (*inputs, *desc), launch, {"y": y, "dy": dy, "lse": lse}, {"y": ref, "dy": dref, "lse": normalizer}
    )
