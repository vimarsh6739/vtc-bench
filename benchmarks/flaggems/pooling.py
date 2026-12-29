"""Window reductions with independent per-output cotangents."""

if __package__:
    from .contracts import Case, autograd_case
else:
    from contracts import Case, autograd_case

OPS = (
    "avg_pool2d",
    "avg_pool3d",
    "adaptive_avg_pool2d",
    "adaptive_avg_pool3d_tile",
    "adaptive_avg_pool3d_vec",
)


def make(op, config, rand, generated):
    import flag_gems as fg
    import torch.nn.functional as F

    tail = config == "tail"
    if op.startswith("adaptive_avg_pool3d"):
        if op.endswith("tile"):
            shape, size = (
                ((2, 3, 9, 13, 17), (4, 7, 9))
                if tail
                else ((2, 8, 31, 31, 31), (7, 7, 7))
            )
        else:
            shape, size = (
                ((2, 16, 15, 17, 19), (8, 9, 10))
                if tail
                else ((4, 32, 17, 17, 17), (8, 8, 8))
            )
        return autograd_case(
            {"x": rand(*shape)},
            ("x",),
            lambda x: fg.adaptive_avg_pool3d(x, size),
            lambda x: F.adaptive_avg_pool3d(x, size),
        )

    if op == "adaptive_avg_pool2d":
        shape, size = (
            ((2, 3, 29, 37), (11, 13)) if tail else ((8, 16, 65, 65), (32, 32))
        )
        return Case(
            {"x": rand(*shape)},
            ("x",),
            lambda x: fg.adaptive_avg_pool2d(x, size),
            lambda x: F.adaptive_avg_pool2d(x, size),
            lambda xs, ys, dy: fg._adaptive_avg_pool2d_backward(dy[0], xs[0]),
        )

    if op == "avg_pool2d":
        shape = (2, 3, 31, 37) if tail else (8, 16, 64, 64)
    else:
        shape = (2, 3, 9, 13, 17) if tail else (4, 8, 16, 32, 32)
    params = (3, 2, 1, False, False, None)
    forward = getattr(fg, op)
    backward = getattr(fg, op + "_backward")
    oracle = getattr(F, op)
    return Case(
        {"x": rand(*shape)},
        ("x",),
        lambda x: forward(x, *params),
        lambda x: oracle(x, *params),
        lambda xs, ys, dy: backward(dy[0], xs[0], *params),
    )
