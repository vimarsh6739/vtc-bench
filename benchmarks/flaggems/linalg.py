"""Householder and matrix-function comparisons."""

if __package__:
    from .contracts import Case, autograd_case
else:
    from contracts import Case, autograd_case


OPS = (
    "ormqr_replay",
    "ormqr_replay_double",
    "ormqr_left",
    "ormqr_left_double",
    "ormqr_right",
    "ormqr_right_double",
    "ormqr_tile_left",
    "ormqr_tile_right",
)


def make(op, config, rand, generated):
    return _ormqr(op, config, rand, generated)


def _ormqr(op, config, rand, generated):
    import torch
    import flag_gems as fg
    from flag_gems.ops.ormqr import _reflect, ormqr_backward

    key = op.removeprefix("ormqr_").removesuffix("_double")
    left = not key.endswith("right")
    tiled = key.startswith("tile")
    rows, cols = (
        ((135, 9) if config == "tail" else (256, 16))
        if tiled
        else ((13, 7) if config == "tail" else (16, 8))
    )
    a, tau = torch.geqrf(rand(2, rows, 1))
    c = rand(2, rows, cols) if left else rand(2, cols, rows)
    inputs = dict(packed=a.contiguous(), tau=tau.contiguous(), other=c)

    def reference(a, tau, x):
        # Materialize the full reflector independently, including the
        # implicit one. The packed diagonal is not a vector entry.
        v = torch.cat((torch.ones_like(tau), a[:, 1:, 0]), 1)
        h = (
            torch.eye(rows, dtype=x.dtype)[None, :, :]
            - tau[:, :, None] * v[:, :, None] * v[:, None, :]
        )
        return h @ x if left else x @ h

    def forward(a, tau, x):
        if key != "replay":
            return fg.ormqr(a, tau, x, left=left, transpose=False)
        import triton

        y = torch.empty_like(x)
        args = (
            rows,
            cols,
            0,
            tuple(a.stride()),
            tuple(tau.stride()),
            tuple(x.stride()),
            tuple(y.stride()),
        )
        tile = (triton.next_power_of_2(rows), triton.next_power_of_2(cols))
        if generated:
            _reflect[(2,)](
                a, tau, x, y, *args, (2,), *tile, num_warps=8, enable_fp_fusion=False
            )
        else:
            _reflect[(2,)](
                a,
                tau,
                x,
                y,
                None,
                None,
                None,
                None,
                *args,
                tuple(x.stride()),
                tuple(a.stride()),
                tuple(tau.stride()),
                tuple(x.stride()),
                (2,),
                False,
                *tile,
                num_warps=8,
                enable_fp_fusion=False,
            )
        return y

    zero = "zero_gradient_kernel_rank_1"
    copy = "_copy_value_kernel_rank_1"
    options = dict(
        preprocess=(zero, zero, copy, zero if key == "replay" else copy),
        reference_preprocess=(zero,),
    )
    if key == "replay":

        def backward(xs, ys, dy):
            return ormqr_backward(*xs, dy[0], left, False)

        return Case(inputs, tuple(inputs), forward, reference, backward, **options)
    return autograd_case(inputs, tuple(inputs), forward, reference, **options)
