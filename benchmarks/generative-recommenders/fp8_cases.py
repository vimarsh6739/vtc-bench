"""Primal FP8 storage and the differentiable training result have separate contracts."""

import torch
from torch.nn import functional as F

from generative_recommenders.ops.triton import triton_fp8 as fp8


def quantize(y):
    """Independent per-row E4M3FN rounding in CPU PyTorch."""
    scale = y.abs().amax(dim=1).clamp_min(1.0e-12) / 448.0
    codes = (y / scale[:, None]).float().to(torch.float8_e4m3fn)
    return {"codes": codes.double(), "scale": scale}


def fp8_scale(config, generated, rand, case):
    # A gapped row layout has a known out-of-bounds store at the reference
    # revision. A transposed input exercises its safe contiguous-copy path.
    x = rand(513, 37).t() if config == "transposed" else rand(43, 75)
    if config == "ties":
        x[0].zero_()
        x[1].fill_(1e-14)
        x[2:, 0], x[2:, -1] = 8.0, -8.0
    run = fp8.triton_quantize_fp8_per_row_with_scale_grad if generated else fp8.triton_quantize_fp8_per_row
    extra = {}

    def forward(x):
        extra["codes"], scale = run(x)
        return scale

    def auxiliary(oracle):
        if oracle is not None:
            return {"codes": quantize(x.double())["codes"]}
        return extra

    return case(
        dict(x=x),
        forward,
        lambda x: x.abs().amax(dim=1).clamp_min(1.0e-12) / 448.0,
        auxiliary=auxiliary,
    )


def fp8_norm(config, rand, case):
    n, d = (63, 93) if config == "tail" else (71, 128)
    inputs = dict(
        x=rand(n, d), weight=rand(d, precision=torch.float32), bias=rand(d, precision=torch.float32)
    )
    eps = 1.0e-6
    extra = {}

    def forward(x, w, b):
        y, extra["codes"], extra["scale"] = fp8.triton_layer_norm_fp8_quantize(x, w, b, eps)
        return y

    def auxiliary(oracle):
        return quantize(oracle[0]) if oracle is not None else extra

    return case(
        inputs,
        forward,
        lambda x, w, b: F.layer_norm(x, (d,), w, b, eps),
        active=("weight",) if config == "weight-only" else None,
        auxiliary=auxiliary,
    )


def hstu_pullback(generated, dy, inputs, stats, launch, options, replay):
    # The projection normally forms dY with an outer GEMM. The benchmark
    # starts at that boundary and supplies the same random dY to both arms.
    block, warps, seed = launch
    kwargs = dict(seed=seed, compute_y=replay, **options)
    if generated:
        return fp8.triton_hstu_output_fp8_quantize_bwd(dy, *inputs, block, warps, **kwargs)
    from generative_recommenders.ops.triton import triton_hstu_linear as linear

    return linear.triton_layer_norm_mul_dropout_bwd(dy, *inputs, *stats, block, warps, **kwargs)


def fp8_hstu(config, seed, generated, rand, case):
    from dropout import inline_mask

    n, d = (63, 93) if config in ("u", "x", "dropout") else (71, 64)
    concat_u = config in ("concat", "u", "replay")
    concat_x = config in ("concat", "x", "replay")
    silu = config == "u"
    activation = "sigmoid" if config in ("u", "concat") else "silu" if config in ("x", "replay") else "none"
    training = config in ("dropout", "concat", "replay")
    prob = 0.375 if training else 0.0
    rng_seed = (1 << 40) + seed
    eps = 1.0e-6
    options = dict(
        eps=eps,
        dropout_ratio=prob,
        training=training,
        silu_u=silu,
        concat_u=concat_u,
        concat_x=concat_x,
        mul_u_activation_type=activation,
    )
    tensors = dict(
        x=rand(n, d),
        u=rand(n, d),
        weight=rand(d, precision=torch.float32),
        bias=rand(d, precision=torch.float32),
    )
    count = 1 + int(concat_u) + int(concat_x)
    block = 1 << (d - 1).bit_length()
    keep = inline_mask(rng_seed, n, d, count, prob, 3 * block, False, spacing=block) if training else 1.0
    replay = config == "replay"
    extra = {}

    class HSTU(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, u, w, b):
            y, extra["codes"], extra["scale"], m, r, *launch = fp8.triton_hstu_output_fp8_quantize_fwd(
                x, u, w, b, seed=rng_seed, save_y=True, **options
            )
            ctx.save_for_backward(x, u, w, b, m, r)
            ctx.launch = launch
            return y

        @staticmethod
        def backward(ctx, dy):
            args = ctx.saved_tensors
            *grads, y = hstu_pullback(generated, dy, args[:4], args[4:], ctx.launch, options, replay)
            if replay:
                extra["replayed_y"] = y
            return tuple(grads)

    def auxiliary(oracle):
        if oracle is None:
            return extra
        values = quantize(oracle[0])
        if replay:
            values["replayed_y"] = oracle[0]
        return values

    def reference(x, u, w, b):
        z = F.layer_norm(x, (d,), w, b, eps)
        gate = F.silu(u) if activation == "silu" else u.sigmoid() if activation == "sigmoid" else u
        parts = [z * gate]
        if concat_x:
            parts.insert(0, x)
        if concat_u:
            parts.insert(0, F.silu(u) if silu else u)
        values = torch.cat(parts, 1)
        # The masked branch stores +0, including for negative inputs.
        return torch.where(keep, values / (1 - prob), 0.0) if training else values

    return case(tensors, HSTU.apply, reference, auxiliary=auxiliary)


def fp8_addmm(config, dtype, rand, case):
    """Supply the prepacked matrices so only the actual GEMM is launched."""
    rows, cols, k = (129, 95, 73) if config == "tail" else (37, 48, 64)
    bias = rand(rows, cols) if config == "matrix" else rand(cols)
    x = rand(rows, k)
    w = rand(k, cols)
    lhs, rhs = quantize(x.double()), quantize(w.T.contiguous().double())
    tensors = dict(
        bias=bias,
        x=x,
        w=w,
        a=lhs["codes"].to(torch.float8_e4m3fn),
        b=rhs["codes"].to(torch.float8_e4m3fn),
        sa=lhs["scale"].float(),
        sb=rhs["scale"].float(),
    )

    def forward(*args):
        return fp8.triton_fp8_rowwise_addmm(*args, out_dtype=dtype, use_fast_accum=config != "no-fast-accum")

    def reference(bias, x, w, a, b, sa, sb):
        return (a @ b.T) * sa[:, None] * sb[None, :] + bias

    return case(
        tensors,
        forward,
        reference,
        active=("bias", "x", "w"),
        gradient_oracle=lambda bias, x, w, *_: x @ w + bias,
    )
