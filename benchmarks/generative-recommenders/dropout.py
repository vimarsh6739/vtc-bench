"""FP64 fused normalization references and independent Philox dropout masks."""

import numpy as np
import torch
from torch.nn import functional as F

from generative_recommenders.ops.triton import triton_hstu_linear as ops


def uniforms(seed, offsets):
    """Philox4x32-10 at small nonnegative counters, with Triton's float conversion."""
    mask = (1 << 32) - 1
    a = offsets.astype(np.uint64)
    b = c = d = np.zeros_like(a)
    for i in range(10):
        # Random123's 4x32 round constants. The low counter word encodes
        # the row and column, the other three are zero on entry.
        ac = a * 0xD2511F53
        cc = c * 0xCD9E8D57
        lo = (seed + i * 0x9E3779B9) & mask
        hi = ((seed >> 32) + i * 0xBB67AE85) & mask
        a, b = (cc >> 32) ^ b ^ lo, cc & mask
        c, d = (ac >> 32) ^ d ^ hi, ac & mask
    return tuple(
        np.minimum(word, mask - word).astype(np.float32) * np.float32(4.6566127342e-10)
        for word in (a, b, c, d)
    )


def packed_mask(seed, n, d, parts, probability):
    # The mask producer gives four consecutive rows a single counter.
    # The low bit is the final (gated) output, irrespective of concat flags.
    block = 1 << (d - 1).bit_length()
    base = np.arange((n + 3) // 4)[:, None] * parts * block + np.arange(d)
    columns = []
    for j in reversed(range(parts)):
        values = np.stack(uniforms(seed, base + j * block), axis=1).reshape(-1, d)
        columns.append(values[:n] > probability)
    return torch.from_numpy(np.concatenate(columns, axis=1))


def inline_mask(seed, n, d, parts, probability, stride, vectorized, *, spacing=None):
    spacing = d if spacing is None else spacing
    offsets = np.arange(n)[:, None] * stride + np.arange(d)
    if vectorized:
        values = uniforms(seed, offsets)[:parts]
    else:
        values = [uniforms(seed, offsets + i * spacing)[0] for i in range(parts)]
    return torch.from_numpy(np.concatenate(values, axis=1) > probability)


def layer_dropout(op, config, dtype, seed, rand, case):
    rms = config == "rms"
    concat_u = config in ("concat", "u", "rms", "replay", "fast")
    concat_x = config in ("concat", "x", "replay", "fast")
    silu = config in ("concat", "u")
    activation = "sigmoid" if config in ("x", "concat") else "silu" if config in ("u", "replay") else "none"
    n, d = (71, 128 if op == "ln-dropout-rng" else 93)
    eps, prob = 1e-6, 0.0 if config == "eval" else 0.375
    rng_seed = (1 << 40) + seed
    inputs = dict(x=rand(n, d), u=rand(n, d), weight=rand(d, precision=torch.float32))
    if not rms:
        inputs["bias"] = rand(d, precision=torch.float32)
    options = dict(
        eps=eps,
        dropout_ratio=prob,
        training=config != "eval",
        silu_u=silu,
        concat_u=concat_u,
        concat_x=concat_x,
        mul_u_activation_type=activation,
        use_rms_norm=rms,
    )
    count = 1 + int(concat_u) + int(concat_x)
    if op == "ln-dropout-rng":
        keep = packed_mask(rng_seed, n, d, count, prob)
    elif config == "eval":
        keep = 1.0
    else:
        pitch = 3 * (1 << (d - 1).bit_length())
        keep = inline_mask(rng_seed, n, d, count, prob, pitch, config == "fast")

    extra = {}

    def reconstructed(oracle):
        return {"replayed_y": oracle[0] if oracle is not None else extra.pop("y")}

    class Layer(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, u, weight, bias):
            y, mean, rstd, block, warps, returned, mask = ops.triton_layer_norm_mul_dropout_fwd(
                x, u, weight, bias, seed=rng_seed, **options
            )
            ctx.save_for_backward(x, u, weight, bias, mean, rstd, mask)
            ctx.meta = block, warps, returned
            return y

        @staticmethod
        def backward(ctx, dy):
            x, u, w, b, m, r, mask = ctx.saved_tensors
            block, warps, returned = ctx.meta
            dx, du, dw, db, y = ops.triton_layer_norm_mul_dropout_bwd(
                dy,
                x,
                u,
                w,
                b,
                m,
                r,
                block,
                warps,
                seed=returned,
                random_mask=mask,
                compute_y=config == "replay",
                **options,
            )
            if config == "replay":
                extra["y"] = y
            return dx, du, dw, None if rms else db

    def forward(x, u, w, b=None):
        return Layer.apply(x, u, w, b if b is not None else w.new_empty(0))

    def reference(x, u, w, b=None):
        if rms:
            y = x * torch.rsqrt(x.square().mean(1, keepdim=True) + eps) * w
        else:
            y = F.layer_norm(x, (d,), w, b, eps)
        gate = F.silu(u) if activation == "silu" else torch.sigmoid(u) if activation == "sigmoid" else u
        parts = [y * gate]
        if concat_x:
            parts.insert(0, x)
        if concat_u:
            parts.insert(0, F.silu(u) if silu else u)
        return torch.cat(parts, 1) * keep / (1 - prob)

    return case(inputs, forward, reference, auxiliary=reconstructed if config == "replay" else None)


def gated_dropout(op, config, seed, rand, case):
    group = op == "group-dropout"
    n, heads, width = 71, 3, 47
    d = heads * width if group else 93
    concat = config in ("concat", "replay")
    silu = config in ("concat", "silu")
    training = config != "eval"
    probability, eps = 0.375 if training else 0.0, 1.0e-6
    rng_seed = (1 << 40) + seed
    inputs = dict(
        x=rand(n, d),
        u=rand(n, d),
        weight=rand(heads if group else d, precision=torch.float32),
        bias=rand(heads if group else d, precision=torch.float32),
    )
    options = dict(
        eps=eps,
        training=training,
        dropout_ratio=probability,
        silu_u=silu,
        concat_ux=concat,
    )
    if group:
        options.update(num_heads=heads, linear_dim=width)
        fwd = ops.triton_group_norm_mul_dropout_fwd
        bwd = ops.triton_group_norm_mul_dropout_bwd
        pitch = d
    else:
        fwd = ops.helion_layer_norm_mul_dropout_fwd
        bwd = ops.helion_layer_norm_mul_dropout_bwd
        pitch = 1 << (d - 1).bit_length()
    count = 3 if concat else 1
    keep = (
        inline_mask(rng_seed, n, d, count, probability, count * pitch, not group and concat)
        if training
        else 1.0
    )
    extra = {}

    class Gated(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, u, w, b):
            y, m, r, *meta = fwd(x, u, w, b, seed=rng_seed, **options)
            ctx.save_for_backward(x, u, w, b, m, r)
            ctx.meta = meta
            return y

        @staticmethod
        def backward(ctx, dy):
            *launch, returned = ctx.meta
            dx, du, dw, db, y = bwd(
                dy, *ctx.saved_tensors, *launch, seed=returned, compute_y=config == "replay", **options
            )
            if config == "replay":
                extra["y"] = y
            return dx, du, dw, db

    def reference(x, u, w, b):
        if group:
            z = F.group_norm(x.reshape(n, heads, width), heads, w, b, eps).reshape(n, d)
        else:
            z = F.layer_norm(x, (d,), w, b, eps)
        if silu:
            u = F.silu(u)
        y = z * u
        if concat:
            y = torch.cat((u, x, y), 1)
        return y * keep / (1 - probability)

    def reconstructed(oracle):
        return {"replayed_y": oracle[0] if oracle is not None else extra.pop("y")}

    return case(inputs, Gated.apply, reference, auxiliary=reconstructed if config == "replay" else None)
