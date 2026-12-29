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
    # Passive forward results and reconstructed primal values have no
    # incoming seeds. The CPU side receives the FP64 oracle output tuple.
    auxiliary: Callable | None = None
    # The FP8 GEMM has a full-precision training surrogate.
    gradient_oracle: Callable | None = None


def make_case(op, config, dtype, seed, *, generated):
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

    if op in ("addmm", "aot-addmm"):
        if op == "aot-addmm":
            from generative_recommenders.ops.triton_aot import triton_addmm as aot

            # Training defaults to TF32 in the primal regardless of the
            # PyTorch precision flag. Use its explicit IEEE launch option.
            class Aot(torch.autograd.Function):
                @staticmethod
                def forward(ctx, x, w, b):
                    ctx.save_for_backward(x, w, b)
                    return aot._triton_aot_addmm_fwd(x, w, b, allow_tf32=False)

                @staticmethod
                def backward(ctx, dz):
                    x, w, b = ctx.saved_tensors
                    if generated:
                        return aot.triton_addmm_bwd(x, w, dz, b.ndim == 1, b)
                    return aot.triton_addmm_bwd(x, w, dz, b.ndim == 1)

            def triton_addmm(b, x, w):
                return Aot.apply(x, w, b)
        else:
            from generative_recommenders.ops.triton.triton_addmm import triton_addmm

        m, n, k = 83, 127, 99
        x = rand(k, m).t() if config == "transposed" else rand(m, k)
        w = rand(n, k).t() if config == "transposed" else rand(k, n)
        tensors = dict(x=x, w=w, bias=rand(m, n) if config == "matrix" else rand(n))
        return Case(
            tensors,
            lambda x, w, b: triton_addmm(b, x, w),
            lambda x, w, b: x @ w + b,
            active=("w",) if config == "weight-only" else None,
        )

    if op == "addmm-tma":
        from generative_recommenders.ops.triton import triton_addmm as mm

        # SM120 is outside the SM100 dispatch predicate. Call the actual
        # descriptor primal and each checkout's training backward directly.
        class Persistent(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x, w, b):
                ctx.save_for_backward(x, w, b)
                return mm.triton_addmm_fwd_tma_persistent(x, w, b, warp_specialize=False)

            @staticmethod
            def backward(ctx, dz):
                x, w, b = ctx.saved_tensors
                if generated:
                    return mm.triton_addmm_tma_bwd(x, w, b, dz)
                return mm.triton_addmm_bwd(x, w, dz, b.ndim == 1)

        m, n, k = (1541, 320, 64) if config == "multi-tile" else (131, 144, 80)
        tensors = dict(x=rand(m, k), w=rand(k, n), bias=rand(m, n) if config == "matrix" else rand(n))
        return Case(tensors, Persistent.apply, lambda x, w, b: x @ w + b)

    if op == "jagged-bmm":
        from generative_recommenders.ops.triton import triton_jagged as j

        split = config == "split-k"
        lengths, k, n = ([32771], 32, 32) if split else ([73, 0, 131, 17], 35, 47)
        m, batch = sum(lengths), len(lengths)
        w = rand(batch, n, k).transpose(1, 2) if config == "transposed" else rand(batch, k, n)
        elementwise = config == "elementwise"
        tensors = dict(offsets=torch.tensor([0, *lengths]).cumsum(0), x=rand(m, k), w=w)
        if config != "no-bias":
            tensors["bias"] = rand(m if elementwise else batch, n)
        j.set_use_splitk_jagged_dense_bmm_bwd(split)

        def bmm(offsets, x, w, bias=None):
            if bias is None:
                return j.triton_jagged_dense_bmm(max(lengths), offsets, x, w)
            return j.triton_jagged_dense_bmm_add(max(lengths), offsets, x, w, bias, elementwise)

        def bmm_ref(offsets, x, w, bias=None):
            out = torch.cat([a @ b for a, b in zip(x.split(lengths), w, strict=True)])
            if bias is None:
                return out
            return out + (bias if elementwise else bias.repeat_interleave(offsets.diff(), dim=0))

        return Case(tensors, bmm, bmm_ref)

    if op == "layer-norm":
        from generative_recommenders.ops.triton import triton_layer_norm as norm

        n, d = (63, 1025) if config == "wide" else (137, 93)
        x = rand(n, d + 7)[:, :d] if config == "padded" else rand(n, d)
        eps = 1e-5
        return Case(
            dict(x=x),
            lambda x: norm.triton_layer_norm(x, None, None, eps),
            lambda x: torch.nn.functional.layer_norm(x, (d,), eps=eps),
        )

    if op == "weighted-layer-norm":
        from generative_recommenders.ops.triton import triton_layer_norm as norm

        n, d = (8193, 128) if config == "large-n" else (137, 93)
        eps = 1e-5
        x = rand(n, d + 7)[:, :d] if config == "padded" else rand(n, d)
        tensors = dict(x=x, weight=rand(d, precision=torch.float32), bias=rand(d, precision=torch.float32))
        swish = config in ("swish", "traceable")

        class LargeRows(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x, w, b):
                y, mean, rstd = norm.triton_weighted_layer_norm_fwd(x, w, b, eps)
                ctx.save_for_backward(x, w, b, mean, rstd)
                return y

            @staticmethod
            def backward(ctx, dy):
                return norm.triton_weighted_layer_norm_bwd_large_n(
                    dy, *ctx.saved_tensors, eps, norm.compute_BLOCK_D(ctx.saved_tensors[0])
                )

        def weighted(x, w, b):
            if config == "large-n":
                return LargeRows.apply(x, w, b)
            if swish:
                fn = (
                    norm.triton_traceable_swish_layer_norm
                    if config == "traceable"
                    else norm.triton_swish_layer_norm
                )
                return fn(x, [d], w, b, eps)
            return norm.triton_layer_norm(x, w, b, eps)

        def layer_ref(x, w, b):
            out = torch.nn.functional.layer_norm(x, (d,), w, b, eps)
            return x * torch.sigmoid(out) if swish else out

        return Case(tensors, weighted, layer_ref, active=("weight",) if config == "weight-only" else None)

    if op == "rms-norm":
        from generative_recommenders.ops.triton import triton_layer_norm as norm

        n, d = (63, 2049) if config == "wide" else (137, 93)
        x = rand(n, d + 7)[:, :d] if config == "padded" else rand(n, d)
        eps, silu = 1e-6, config == "silu"

        def rms_ref(x, w):
            out = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * w
            return torch.nn.functional.silu(out) if silu else out

        return Case(
            dict(x=x, weight=rand(d, precision=torch.float32)),
            lambda x, w: norm.triton_rms_norm(x, w, eps, silu),
            rms_ref,
            active=("weight",) if config == "weight-only" else None,
        )

    if op in ("hstu-attention", "hstu-persistent"):
        from generative_recommenders.ops.triton import triton_hstu_attention as hstu

        heads = 2
        dq, dv = (128, 128) if config == "head-128" else (32, 16)
        contextual = 3 if config in ("context-window", "min-full") else 0
        # A 32 x 64 reference tile can double-count target diagonals for
        # a window of 11. Keep that pinned failure in repros/attention_target.py.
        # This window separates the sweeps at every upstream tile size.
        window = {"context-window": 17, "min-full": 11}.get(config, 0)
        full = 9 if config == "min-full" else 0
        targets = config in ("targets", "context-window", "min-full")
        lengths = (79, 35, 11, 129) if targets else (57, 0, 16, 85)
        n, alpha = max(lengths) + 7, dq**-0.5
        rows = sum(lengths)
        tensors = dict(
            q=rand(rows, heads, dq),
            k=rand(rows, heads, dq),
            v=rand(rows, heads, dv),
            offsets=torch.tensor([0, *lengths]).cumsum(0),
        )
        if targets:
            tensors["targets"] = torch.tensor([25, 6, 2, 84])

        def attention(q, k, v, offsets, targets=None):
            if op == "hstu-persistent":
                from persistent import Persistent

                return Persistent.apply(
                    q, k, v, offsets, targets, n, alpha, window, contextual, full, generated
                )
            return hstu.triton_hstu_mha(
                n,
                alpha,
                q,
                k,
                v,
                offsets,
                targets,
                window,
                contextual,
                full,
                sort_by_length=config == "sorted",
                enable_tma=config == "tma",
            )

        def attention_ref(q, k, v, offsets, targets=None):
            # Work directly on ragged sequences. Context items have one
            # common time index. Targets share the last time index and
            # can see themselves, with no cross-target attention.
            parts = []
            for i, (a, b) in enumerate(pairwise(offsets.tolist())):
                size = b - a
                if not size:
                    continue
                time = (torch.arange(size) - max(contextual - 1, 0)).clamp_min(0)
                cutoff = size - max(contextual - 1, 0)
                if targets is not None:
                    cutoff -= int(targets[i])
                    time = time.clamp_max(cutoff)
                age = time[:, None] - time[None, :]
                mask = torch.eye(size, dtype=torch.bool) | (age > 0)
                if window:
                    mask &= (age <= window) | ((time[:, None] >= cutoff - full) if full else False)
                if contextual:
                    mask |= (time[:, None] == 0) & (time[None, :] < cutoff)
                logits = torch.einsum("ihd,jhd->hij", q[a:b], k[a:b]) * alpha
                scores = torch.nn.functional.silu(logits) * mask / n
                parts.append(torch.einsum("hij,jhd->ihd", scores, v[a:b]))
            return torch.cat(parts)

        return Case(tensors, attention, attention_ref, active=("v",) if config == "value-only" else None)

    if op in ("ln-dropout-rng", "ln-dropout"):
        from dropout import layer_dropout

        return layer_dropout(op, config, dtype, seed, rand, Case)

    if op in ("group-dropout", "helion-dropout"):
        from dropout import gated_dropout

        return gated_dropout(op, config, seed, rand, Case)

    if op == "swiglu":
        from generative_recommenders.ops.triton.triton_swiglu import triton_swiglu_fwd

        m, n, k = 71, 95, 79
        x = rand(m, k) if config != "transposed" else rand(k, m).t()
        inputs = dict(x=x * 0.25, gate=rand(n, k) * 0.25, up=rand(k, n).t() * 0.25)
        return Case(
            inputs,
            triton_swiglu_fwd,
            lambda x, g, u: torch.nn.functional.silu(x @ g.T) * (x @ u.T),
            active={"gate-only": ("gate",), "no-gate-grad": ("x", "up")}.get(config),
        )

    if op == "fp8-row-scale":
        from fp8_cases import fp8_scale

        return fp8_scale(config, generated, rand, Case)

    if op == "fp8-addmm-surrogate":
        from fp8_cases import fp8_addmm

        return fp8_addmm(config, dtype, rand, Case)

    if op == "fp8-layer-norm":
        from fp8_cases import fp8_norm

        return fp8_norm(config, rand, Case)

    if op == "fp8-hstu-output":
        from fp8_cases import fp8_hstu

        return fp8_hstu(config, seed, generated, rand, Case)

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
