"""Window reductions with independent per-output cotangents."""

if __package__:
    from .contracts import Case, autograd_case
else:
    from contracts import Case, autograd_case

OPS = (
    "adaptive_max_pool3d_direct",
    "adaptive_max_pool3d_cooperative",
    "adaptive_max_pool3d_depth",
    "adaptive_max_pool3d_depth_spatial",
    "fractional_max_pool2d",
    "fractional_max_pool3d",
    "max_pool2d",
    "max_pool3d",
    "adaptive_max_pool2d",
    "avg_pool2d",
    "avg_pool3d",
    "adaptive_avg_pool2d",
    "adaptive_avg_pool3d_tile",
    "adaptive_avg_pool3d_vec",
)


def _pool_casts(x):
    if x.element_size() >= 4:
        return {}
    cast = f"_copy_kernel_kernel_rank_{x.ndim}"
    return dict(preprocess=(cast, cast), postprocess=(cast,), kernel_scope=False)


def make(op, config, rand, generated):
    import flag_gems as fg
    import torch.nn.functional as F

    tail = config == "tail"
    if op.startswith("adaptive_max_pool3d_"):
        route = op.removeprefix("adaptive_max_pool3d_")
        scheduled = route == "depth_spatial"
        if route == "cooperative":
            shape = (2, 3, 17, 21, 15) if tail else (4, 16, 32, 32, 32)
            size = (1, 1, 1)
        elif route == "direct":
            shape = (2, 3, 7, 13, 17) if tail else (4, 8, 16, 32, 32)
            size = (4, 7, 8) if tail else (7, 13, 13)
        else:
            shape = (2, 3, 19, 11, 7) if tail else (4, 8, 32, 32, 32)
            size = (
                (1, 5, 4)
                if scheduled and tail
                else (1, 13, 13) if scheduled else (1, *shape[3:])
            )
        x = rand(*shape)
        if scheduled:
            # Make the winning input depth unique despite BF16 rounding.
            # The H,W fold and D fold order equal tuples differently.
            x[:, :, 2] += 16.0
        return Case(
            {"x": x},
            ("x",),
            lambda a: fg.adaptive_max_pool3d(a, size),
            lambda a: F.adaptive_max_pool3d(a, size, return_indices=True),
            lambda xs, ys, dy: fg.adaptive_max_pool3d_backward(dy[0], xs[0], ys[1]),
            generated_launches=1 + int(scheduled),
            replay_launches=int(scheduled),
            **_pool_casts(x),
        )
    if op in ("fractional_max_pool2d", "fractional_max_pool3d"):
        d = int(op[-2])
        if d == 2:
            shape = (2, 3, 9, 15) if tail else (8, 16, 51, 51)
        else:
            shape = (2, 3, 9, 9, 15) if tail else (4, 8, 15, 27, 27)
        size = tuple(1 + 2 * (n - 3) // 3 for n in shape[2:])
        x = rand(*shape)
        x[0, 0, ..., 1:3, 1:3] = 16
        # Distinct, exactly representable samples and an interval ratio of 3/2.
        samples = rand(*shape[:2], d).mul(8).round().remainder(8).div(8)

        def primal(a, u):
            return getattr(fg, op)(a, 3, size, return_indices=True, _random_samples=u)

        def oracle(a, u):
            # FlagGems uses H,W. Native PyTorch uses W,H in 2D.
            native = u.flip(-1) if d == 2 else u
            return getattr(F, op)(
                a, 3, size, return_indices=True, _random_samples=native
            )

        def vjp(xs, ys, dy):
            return getattr(fg, op + "_backward")(dy[0], xs[0], 3, size, ys[1])

        return Case(
            {"x": x, "samples": samples}, ("x",), primal, oracle, vjp, **_pool_casts(x)
        )
    if op in ("max_pool2d", "max_pool3d", "adaptive_max_pool2d"):
        d = int(op[-2])
        if d == 2:
            shape = (2, 3, 17, 23) if tail else (8, 16, 64, 64)
        else:
            shape = (2, 3, 7, 13, 17) if tail else (4, 8, 16, 32, 32)
        x = rand(*shape)
        # Overlap adjacent windows and force equal maxima in one plane.
        x[0, 0, ..., 1:3, 1:3] = 16
        if op.startswith("adaptive"):
            size = (11, 14) if tail else (27, 27)

            def primal(a):
                return fg.adaptive_max_pool2d(a, size)

            def oracle(a):
                return F.adaptive_max_pool2d(a, size, return_indices=True)

            def vjp(xs, ys, dy):
                return fg.adaptive_max_pool2d_backward(dy[0], xs[0], ys[1])

        else:
            args = ((3,) * d, (2,) * d, (1,) * d, (1,) * d, tail)

            def primal(a):
                return getattr(fg, op + "_with_indices")(a, *args)

            def oracle(a):
                return getattr(F, op)(a, *args, return_indices=True)

            def vjp(xs, ys, dy):
                return getattr(fg, op + "_with_indices_backward")(
                    dy[0], xs[0], *args, ys[1]
                )

        return Case({"x": x}, ("x",), primal, oracle, vjp, **_pool_casts(x))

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
