"""Matrix operations with direct backward entry points."""

if __package__:
    from .contracts import Case, autograd_case
else:
    from contracts import Case, autograd_case

OPS = (
    "tensordot",
    "tensordot_left",
    "trilinear",
    "linear",
    "linear_gemv",
    "linear_split",
    "linear_transpose",
    "ger",
    "ger_complex",
    "outer",
    "mm",
    "mm_syrk",
    "bmm",
    "baddbmm",
    "addbmm",
    "mv",
    "addmv",
    "addmm",
)


def make(op, config, rand, generated):
    import flag_gems as fg
    import torch

    rows, cols = (67, 73) if config == "tail" else (512, 1024)
    if op.startswith("tensordot"):
        m, i, j, n = (11, 3, 7, 19) if config == "tail" else (64, 4, 16, 64)
        left = op == "tensordot_left"
        axes = ([1, 2], [0, 1])
        args = dict(x=rand(m, i, j), y=rand(i, j, n))
        narrow = args["x"].dtype in (torch.float16, torch.bfloat16)
        return autograd_case(
            args,
            ("x",) if left else ("x", "y"),
            lambda x, y: fg.tensordot(x, y, *axes),
            lambda x, y: torch.tensordot(x, y, dims=axes),
            handwritten_launches=1 if left else 2,
            preprocess=(
                ("_copy_kernel_kernel_rank_3",) * 2 + ("_copy_kernel_kernel_rank_2",)
                if narrow
                else ()
            ),
            postprocess=(
                ("_copy_kernel_kernel_rank_3",) * (1 if left else 2) if narrow else ()
            ),
        )
    if op == "trilinear":
        args = {k: rand(rows, cols) for k in ("x", "y", "z")}
        if not generated:
            from flag_gems.ops.trilinear import trilinear_backward

            if __package__:
                from .compat import explicit_tuples
            else:
                from compat import explicit_tuples
            pullback = explicit_tuples(trilinear_backward, "_trilinear_backward_kernel")
            return Case(
                args,
                tuple(args),
                lambda a, b, c: fg._trilinear(a, b, c, [], [], [], []),
                lambda a, b, c: a * b * c,
                lambda xs, ys, dy: pullback(dy[0], *xs, [], [], [], []),
            )
        casts = (
            ("_copy_kernel_kernel_rank_2",)
            if args["x"].dtype in (torch.bfloat16, torch.float16)
            else ()
        )
        return autograd_case(
            args,
            tuple(args),
            lambda a, b, c: fg._trilinear(a, b, c, [], [], [], []),
            lambda a, b, c: a * b * c,
            preprocess=casts * 4,
            postprocess=casts * 3,
        )
    if op.startswith("linear"):
        m, k, n = (
            {
                "linear": (21, 43, 73),
                "linear_gemv": (3, 43, 73),
                "linear_split": (3, 259, 73),
                "linear_transpose": (153, 1024, 1024),
            }
            if config == "tail"
            else {
                "linear": (128, 128, 128),
                "linear_gemv": (4, 128, 128),
                "linear_split": (4, 512, 128),
                "linear_transpose": (192, 1024, 1024),
            }
        )[op]
        args = {"x": rand(m, k), "weight": rand(n, k), "bias": rand(n)}

        def backward(xs, ys, dy):
            return fg.linear_backward(xs[0], dy[0], xs[1], (True, True, True))

        return Case(
            args,
            tuple(args),
            fg.linear,
            torch.nn.functional.linear,
            backward,
            handwritten_launches=3,
            generated_launches=2 if op in ("linear_split", "linear_transpose") else 1,
            replay_launches=int(op == "linear_transpose"),
        )
    if op in ("ger", "ger_complex", "outer"):
        if op == "ger_complex":
            # Keep independent FP32 real component inputs and cotangents.
            # FP64 views in the oracle give complex128 arithmetic.
            def pair(fn, x, y):
                return torch.view_as_real(
                    fn(torch.view_as_complex(x), torch.view_as_complex(y))
                )

            return autograd_case(
                {"a": rand(rows, 2), "b": rand(cols, 2)},
                ("a", "b"),
                lambda x, y: pair(fg.ger, x, y),
                lambda x, y: pair(torch.outer, x, y),
                handwritten_launches=2,
            )
        return autograd_case(
            {"a": rand(rows), "b": rand(cols)},
            ("a", "b"),
            getattr(fg, op),
            torch.outer,
            handwritten_launches=2,
        )
    if op in ("mm", "mm_syrk"):
        m, k, n = (67, 43, 73) if config == "tail" else (128, 128, 128)
        x = rand(m, k)
        if generated:
            from flag_gems.ops.mm import mm_primal_vjp as pullback, syrk_primal_vjp
        else:
            # The public dispatcher guards on GPU model. Call the portable
            # Triton body of the fused Hopper implementation directly.
            from flag_gems.runtime.backend._nvidia.hopper.ops.mm import (
                mm_backward as pullback,
            )
        if op == "mm":
            return Case(
                {"a": x, "b": rand(k, n)},
                ("a", "b"),
                fg.mm,
                torch.mm,
                lambda xs, ys, dy: pullback(dy[0], *xs, (True, True)),
            )
        if generated:
            return Case(
                {"a": x},
                ("a",),
                lambda a: fg.mm(a, a.t()),
                lambda a: a @ a.t(),
                lambda xs, ys, dy: syrk_primal_vjp(dy[0], xs[0]),
                kernel_scope=False,
            )

        class Product(torch.autograd.Function):
            @staticmethod
            def forward(ctx, a, b):
                ctx.save_for_backward(a, b)
                return fg.mm(a, b)

            @staticmethod
            def backward(ctx, dy):
                return pullback(dy, *ctx.saved_tensors, ctx.needs_input_grad)

        # PyTorch owns gradient accumulation through the transpose view.
        return autograd_case(
            {"a": x},
            ("a",),
            lambda a: Product.apply(a, a.t()),
            lambda a: a @ a.t(),
            kernel_scope=False,
        )
    if op in ("bmm", "baddbmm"):
        b, m, k, n = (2, 41, 37, 23) if config == "tail" else (4, 128, 128, 128)
        args = {"a": rand(b, m, k), "b": rand(b, k, n)}
        if op == "bmm":
            return autograd_case(args, tuple(args), fg.bmm, torch.bmm)
        params = dict(alpha=0.75, beta=-0.5)
        args = {"bias": rand(n), **args}
        return autograd_case(
            args,
            tuple(args),
            lambda *x: fg.baddbmm(*x, **params),
            lambda *x: torch.baddbmm(*x, **params),
            kernel_scope=args["a"].dtype == torch.float32,
        )
    if op == "mv":
        return Case(
            {"a": rand(rows, cols), "v": rand(cols)},
            ("a", "v"),
            fg.mv,
            torch.mv,
            lambda xs, ys, dy: fg.mv_backward(dy[0], *xs),
        )

    if op == "addmv":
        params = dict(alpha=0.75, beta=-0.5)
        return Case(
            {"bias": rand(rows), "a": rand(rows, cols), "v": rand(cols)},
            ("bias", "a", "v"),
            lambda *x: fg.addmv(*x, **params),
            lambda *x: torch.addmv(*x, **params),
            lambda xs, ys, dy: fg.addmv_backward(dy[0], *xs[1:], **params),
        )

    if op == "addmm":
        k = 43 if config == "tail" else 256
        params = dict(alpha=0.75, beta=-0.5)
        return Case(
            {"bias": rand(rows, cols), "a": rand(rows, k), "b": rand(k, cols)},
            ("bias", "a", "b"),
            lambda *x: fg.addmm(*x, **params),
            lambda *x: torch.addmm(*x, **params),
            lambda xs, ys, dy: fg.addmm_backward(dy[0], *xs[1:], **params),
        )
    if op == "addbmm":
        b, m, n, k = (2, 31, 17, 29) if config == "tail" else (4, 128, 128, 128)
        params = dict(alpha=0.75, beta=-0.5)
        return Case(
            {"bias": rand(m, n), "a": rand(b, m, k), "b": rand(b, k, n)},
            ("bias", "a", "b"),
            lambda *x: fg.addbmm(*x, **params),
            lambda *x: torch.addbmm(*x, **params),
            lambda xs, ys, dy: fg.addbmm_backward(dy[0], *xs[1:], **params),
        )
    raise KeyError(op)
