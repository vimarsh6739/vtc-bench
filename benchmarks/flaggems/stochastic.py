"""Seeded training kernels. Check the realized randomness as well as the VJP."""

from importlib import import_module
import math

if __package__:
    from .activation import _philox
    from .contracts import Case
else:
    from activation import _philox
    from contracts import Case


OPS = (
    "dropout",
    "dropout_native",
    "dropout_experimental",
    "fused_dropout",
    "fused_dropout_double",
    "fused_dropout_mask",
    "fused_dropout_1d",
    "fused_dropout_1d_double",
    "dropout_inplace",
    "alpha_dropout",
    "alpha_dropout_inplace",
    "feature_alpha_dropout",
    "feature_alpha_dropout_inplace",
    "feature_dropout",
)


def make(op, config, rand, generated):
    import torch
    import flag_gems as fg

    if op.startswith("feature_"):
        return _features(op, config, rand, generated)
    n = 4113 if config == "tail" else 65536
    x = rand(n)
    x[::79] = 0
    seed = torch.initial_seed()
    offset = 1236
    p = 0.375
    keep_p = 1.0 - p
    basic = import_module("flag_gems.ops.dropout")

    if op.startswith("fused_dropout"):
        mod = import_module("flag_gems.ops._fused_dropout")
        word_lane = "_1d" in op
        kernel = (
            mod._fused_dropout_kernel_1d if word_lane else mod._fused_dropout_kernel
        )
        # Offsets are counted in 32-bit words and the stream is
        # interleaved. One four-lane group per Philox counter.
        mask = (_philox(n, 1, seed, offset // 4) < keep_p).byte()

        def forward(t):
            out = torch.empty_like(t)
            decisions = torch.empty_like(t, dtype=torch.uint8)
            kernel[((n + 1023) // 1024,)](
                t,
                out,
                decisions,
                n,
                seed,
                offset,
                keep_p,
                (),
                (),
                (),
                True,
                BLOCK=256,
                enable_fp_fusion=False,
            )
            return out, decisions

        def backward(xs, ys, dy):
            if generated and op != "fused_dropout_mask":
                fn = mod.saved_mask_vjp_1d if word_lane else mod.saved_mask_vjp
                return fn(dy[0], xs[0], ys[1], keep_p, seed, offset)
            return fg.fused_dropout_backward(dy[0], ys[1], keep_p)

        return Case(
            dict(x=x),
            ("x",),
            forward,
            lambda t: (t * mask / keep_p, mask),
            backward,
            capture_graph=x.dtype != torch.float64,
        )

    # The ordinary and alpha kernels place the four output words
    # in consecutive tiles within each CTA.
    block = basic.dropout_forward_kernel.values["BLOCK"]({"N": n})
    grid = ((n + 4 * block - 1) // (4 * block),)
    mask = _philox(n, block, seed, offset) > p

    def basic_forward(t):
        out = torch.empty_like(t)
        decisions = torch.empty_like(t, dtype=torch.bool)
        basic.dropout_forward_kernel[grid](t, out, decisions, n, p, seed, offset)
        return out, decisions

    if op in ("dropout", "dropout_native", "dropout_experimental"):
        fn = basic.dropout_backward
        if not generated and op == "dropout_native":
            fn = fg.native_dropout_backward
        if not generated and op == "dropout_experimental":
            fn = import_module(
                "flag_gems.experimental_ops.native_dropout_backward"
            ).native_dropout_backward
        return Case(
            dict(x=x),
            ("x",),
            basic_forward,
            lambda t: (t * mask / keep_p, mask),
            lambda xs, ys, dy: fn(dy[0], ys[1], 1.0 / keep_p),
        )

    inplace = op.endswith("_inplace")
    alpha = op.startswith("alpha_")
    mod = import_module(
        "flag_gems.ops." + op.removesuffix("_inplace") + ("_" if inplace else "")
    )
    scale = mod._alpha_dropout_affine(p)[0] if alpha else 1.0 / keep_p

    def forward(t):
        if not alpha:
            out = t.clone()
            mod.dropout_inplace_kernel[grid](out, n, p, seed, offset)
        elif inplace:
            out = t.clone()
            mod._alpha_dropout_inplace_kernel[grid](
                out, n, p, *mod._alpha_dropout_affine(p), seed, offset
            )
        else:
            out = torch.empty_like(t)
            mod.alpha_dropout_forward_kernel[grid](
                t, out, n, p, *mod._alpha_dropout_affine(p), seed, offset
            )
        return out

    def oracle(t):
        if not alpha:
            return t * mask / keep_p
        a = 1.7580993408473766
        return (torch.where(mask, t, -a) + a * p) / math.sqrt(
            keep_p * (1.0 + p * a * a)
        )

    def backward(xs, ys, dy):
        if generated:
            return mod.replay_vjp(dy[0], xs[0], p, seed, offset)
        # These primals return no mask. Recover the same decisions
        # on the hand side and count this entire extra launch.
        _, decisions = basic_forward(xs[0])
        return basic.dropout_backward(dy[0], decisions, scale)

    return Case(dict(x=x), ("x",), forward, oracle, backward, handwritten_launches=2)


def _features(op, config, rand, generated):
    import torch
    import flag_gems as fg

    shape = (7, 11, 53) if config == "tail" else (16, 64, 128)
    x = rand(*shape)
    p = 0.375
    n = x.numel()
    spatial = shape[-1]
    rows = shape[0] * shape[1]
    inplace = op.endswith("_inplace")
    mod = import_module(
        "flag_gems.ops." + op.removesuffix("_inplace") + ("_" if inplace else "")
    )
    if "alpha" in op:
        keep = rand(rows) > -0.375
        a = 1.7580993408473766
        scale = 1.0 / math.sqrt((1.0 + a * a * p) * (1.0 - p))
        grid = ((n + 1023) // 1024,)

        def forward(t, m):
            args = (spatial, scale, a * scale * p, a * scale * (p - 1.0))
            if inplace:
                out = t.clone()
                mod.feature_alpha_dropout_inplace_apply_kernel[grid](
                    out, m, n, *args, BLOCK_SIZE=1024
                )
            else:
                out = torch.empty_like(t)
                mod.feature_alpha_dropout_apply_kernel[grid](
                    t, m, out, n, shape[1], *args, BLOCK_SIZE=1024
                )
            return out

        def reference(t, m):
            return (torch.where(m.view(*shape[:2], 1), t, -a) + a * p) * scale

        def backward(xs, ys, dy):
            if generated:
                return mod.apply_vjp(dy[0], *xs, p)
            broadcast = xs[1].view(*shape[:2], 1).expand_as(xs[0])
            return fg.native_dropout_backward(dy[0], broadcast, scale)

        return Case(
            dict(x=x, mask=keep),
            ("x",),
            forward,
            reference,
            backward,
            capture_graph=False,
        )

    seed = (torch.initial_seed() ^ 1236) & 0x7FFFFFFF
    threshold = int(p * (1 << 24)) + 1
    scale = 1.0 / (1.0 - p)
    idx = torch.arange(rows, dtype=torch.long)
    h = ((idx ^ seed) * 0x21F0AAAD) & 0xFFFFFFFF
    h = ((h ^ (h >> 16)) * 0x735A2D97) & 0xFFFFFFFF
    mask = ((h >> 8) >= threshold).view(*shape[:2], 1)
    shift = spatial.bit_length() - 1 if spatial & (spatial - 1) == 0 else -1
    block = mod._BLOCK
    grid = (min(mod._MAX_GRID, (n + block - 1) // block),)

    def launch(t, out, factor):
        mod.feature_dropout_kernel[grid](
            t,
            out,
            n,
            seed,
            threshold,
            factor,
            SPATIAL=spatial,
            ROW_SHIFT=shift,
            BLOCK=block,
            EXACT=n % block == 0,
            MODE=mod._MODE_MASK,
            num_warps=1,
        )
        return out

    def backward(xs, ys, dy):
        if generated:
            return mod.replay_vjp(dy[0], xs[0], p, seed)
        # The channel kernel never stores its mask. Recover 0/1
        # decisions with a unit input and the identical mixed seed.
        gates = launch(
            torch.ones_like(xs[0]), torch.empty_like(xs[0], dtype=torch.bool), 1.0
        )
        return fg.native_dropout_backward(dy[0], gates, scale)

    return Case(
        dict(x=x),
        ("x",),
        lambda t: launch(t, torch.empty_like(t), scale),
        lambda t: torch.where(mask, t / (1.0 - p), 0.0),
        backward,
        handwritten_launches=2,
    )
