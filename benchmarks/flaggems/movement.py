"""Linear selection and permutation kernels, including inverse reuse."""

if __package__:
    from .contracts import Case, autograd_case
else:
    from contracts import Case, autograd_case


# Choose by dispatch predicate, including the two exact-tile square sizes.
TRIL = {
    "tril_rows": ((17, 43), (256, 256), 3),
    "tril_flat": ((17, 2053), (128, 3072), -1),
    "tril_exact_row": ((257, 2048), (512, 4096), 5),
    "tril_tile": ((37, 519), (512, 1024), -3),
    "tril_exact_diag0_tile": ((512, 512), (1024, 1024), 0),
    "tril_strided_out_tile": ((3, 37, 93), (8, 128, 256), 1),
}

LINEAR = ("upsample_linear1d", "upsample_bilinear2d", "upsample_trilinear3d")

OPS = (
    *LINEAR,
    *TRIL,
    "rot90",
    "roll_flat",
    "roll_last",
    "roll_single",
    "roll_multi",
    "channel_shuffle",
    "narrow_copy",
    "flipud",
    "flipud_strided",
)


def make(op, config, rand, generated):
    import flag_gems as fg
    import torch

    tail = config == "tail"
    shape = (67, 73) if tail else (512, 1024)
    if op in LINEAR:
        from torch.nn.functional import interpolate

        mode = (
            op.removeprefix("upsample_")
            .removesuffix("1d")
            .removesuffix("2d")
            .removesuffix("3d")
        )
        if mode == "linear":
            shape, size = ((2, 5, 17), (31,)) if tail else ((8, 32, 512), (1024,))
        elif mode == "bilinear":
            shape, size = (
                ((2, 3, 7, 9), (14, 18)) if tail else ((4, 8, 32, 64), (64, 128))
            )
        else:
            shape, size = (
                ((2, 3, 5, 7, 9), (7, 11, 13))
                if tail
                else ((4, 8, 8, 16, 16), (16, 32, 32))
            )
        forward = getattr(fg, op)
        if mode == "bilinear" and generated:
            from flag_gems.ops.upsample_bilinear2d import (
                upsample_bilinear2d_vjp as backward,
            )
        else:
            backward = getattr(fg, op + "_backward")
        return Case(
            {"x": rand(*shape)},
            ("x",),
            lambda x: forward(x, size, False),
            lambda x: interpolate(x, size, mode=mode, align_corners=False),
            lambda xs, ys, dy: backward(dy[0], size, shape, False),
        )
    if op in TRIL:
        small, large, diagonal = TRIL[op]
        x = rand(*(small if tail else large))

        def oracle(x):
            return torch.tril(x, diagonal)

        if op == "tril_strided_out_tile":
            from flag_gems.ops.tril import tril_out

            def forward(x):
                b, m, n = x.shape
                return tril_out(
                    x, diagonal, out=x.new_empty((b, n, m)).transpose(-1, -2)
                )

            if generated:
                from flag_gems.ops.tril import tril_transposed_out_vjp

                def backward(xs, ys, dy):
                    return tril_transposed_out_vjp(dy[0], diagonal)

            else:

                def backward(xs, ys, dy):
                    return fg.tril_backward(dy[0], None, diagonal)

            return Case({"x": x}, ("x",), forward, oracle, backward)
        return autograd_case({"x": x}, ("x",), lambda x: fg.tril(x, diagonal), oracle)
    name = op
    args = ()
    if op == "rot90":
        args = (1, (0, 1))
    if op.startswith("roll_"):
        name = "roll"
        if op == "roll_flat":
            args = (37,)
        elif op == "roll_last":
            shape = (1024, 1025) if tail else (1024, 1024)
            args = (37, -1)
        elif op == "roll_single":
            shape = (13, 37, 11) if tail else (32, 256, 64)
            args = (-19, 1)
        else:
            shape = (11, 37, 13) if tail else (32, 256, 64)
            args = ((5, -7), (0, 2))
    if op == "channel_shuffle":
        shape = (5, 12, 7, 11) if tail else (8, 64, 32, 32)
        args = (3 if tail else 8,)
    if op == "narrow_copy":
        shape = (17, 53, 11) if tail else (32, 256, 64)
        args = (1, 7, 29 if tail else 128)
    x = rand(*shape)
    if op == "flipud_strided":
        name = "flipud"
        x = x.t()
    forward = getattr(fg, name)
    oracle = getattr(torch, name)
    return autograd_case(
        {"x": x}, ("x",), lambda x: forward(x, *args), lambda x: oracle(x, *args)
    )
