"""FlagGems launch pairs. Keep CUDA and library imports in the checkout worker."""

if __package__:
    from .contracts import Case, JointJVP, autograd_case
    from . import (
        sparse_reductions,
        special_functions,
        sparse_products,
        convolutions,
        linalg,
        bags,
        recurrence,
        attentions,
        alignments,
        flash,
        experimental,
        experimental_layout,
        stochastic,
        overwrites,
        inverse_hyperbolic,
        updates,
        division,
        triangular_updates,
        embedding_renorm,
        renormalization,
        partitions,
        aliases,
        sparse,
        order_statistics,
        distances,
        geometry,
        nested,
        masks,
        indexing,
        diagonals,
        batchnorm,
        normalization,
        products,
        matrices,
        activation,
        reductions,
        losses,
        movement,
        pooling,
        arithmetic,
    )
else:
    from contracts import Case, JointJVP, autograd_case
    import sparse_reductions, aliases, partitions, renormalization, embedding_renorm, triangular_updates, division, updates, inverse_hyperbolic, overwrites, stochastic, experimental_layout, experimental, flash, alignments, attentions, recurrence, bags, linalg, convolutions, sparse_products, special_functions, sparse, order_statistics, distances, geometry, nested, masks, indexing, diagonals, batchnorm, normalization, products, matrices, activation, reductions, losses, movement, pooling, arithmetic


PACKED = ("swiglu", "geglu", "reglu")
FUSED = ("gelu_mul", "gelu_tanh_mul", "silu_mul", "silu_mul_clamp")
UNARY = (
    "erf",
    "mish",
    "leaky_relu",
    "abs",
    "deg2rad",
    "rad2deg",
    "log",
    "log1p",
    "log2",
    "log10",
    "hardsigmoid",
    "hardswish",
    "hardtanh",
)
PADDING = tuple(
    f"{mode}_pad{dim}d" for mode in ("replication", "reflection") for dim in (1, 2, 3)
)
RESIZE = tuple(
    f"{prefix}{dim}d"
    for prefix in ("upsample_nearest", "_upsample_nearest_exact")
    for dim in (1, 2, 3)
)
FUSED_RMS = ("fused_rms_none", "fused_rms_x", "fused_rms_all")
SAVED_UNARY = ("sqrt", "rsqrt", "tanh", "reciprocal", "sigmoid")
WEIGHT_NORM = (
    "weight_first",
    "weight_last",
    "weight_middle",
    "wn_first",
    "wn_last",
    "wn_middle",
    "wn_split",
)
OPS = (
    *sparse_reductions.OPS,
    *special_functions.OPS,
    *sparse_products.OPS,
    *convolutions.OPS,
    *linalg.OPS,
    *bags.OPS,
    *recurrence.OPS,
    *attentions.OPS,
    *alignments.OPS,
    *flash.OPS,
    *experimental.OPS,
    *experimental_layout.OPS,
    *stochastic.OPS,
    *overwrites.OPS,
    *inverse_hyperbolic.OPS,
    *updates.OPS,
    *division.OPS,
    *triangular_updates.OPS,
    *embedding_renorm.OPS,
    *renormalization.OPS,
    *partitions.OPS,
    *aliases.OPS,
    *sparse.OPS,
    *order_statistics.OPS,
    *distances.OPS,
    *geometry.OPS,
    *nested.OPS,
    *masks.OPS,
    *indexing.OPS,
    *diagonals.OPS,
    *batchnorm.OPS,
    *normalization.OPS,
    *arithmetic.OPS,
    *pooling.OPS,
    *movement.OPS,
    *losses.OPS,
    *reductions.OPS,
    *products.OPS,
    *matrices.OPS,
    *activation.OPS,
    "addr",
    "dot",
    "dot_staged",
    *WEIGHT_NORM,
    "rms_norm_loop",
    *SAVED_UNARY,
    "rms_norm",
    *FUSED_RMS,
    *RESIZE,
    *PADDING,
    "addcmul_dense",
    "triu",
    "triu_batch",
    "reflection_pad1d_copy",
    *PACKED,
    *UNARY,
    "trace",
    "addcmul",
    "addcdiv",
    "threshold",
    "gelu",
    "gelu_tanh",
    *FUSED,
    "prelu",
    "glu",
    "glu_jvp",
    "glu_backward_jvp",
)


def make_case(op, config, dtype, generated):
    import flag_gems as fg
    import torch
    import torch.nn.functional as F

    rows, cols = (67, 73) if config == "tail" else (512, 1024)

    def rand(*shape):
        return torch.randn(shape, dtype=torch.float32).to(dtype)

    for family in (
        sparse_reductions,
        special_functions,
        sparse_products,
        convolutions,
        linalg,
        bags,
        recurrence,
        attentions,
        alignments,
        flash,
        experimental,
        experimental_layout,
        stochastic,
        overwrites,
        inverse_hyperbolic,
        updates,
        division,
        triangular_updates,
        embedding_renorm,
        renormalization,
        partitions,
        aliases,
        sparse,
        order_statistics,
        distances,
        geometry,
        nested,
        masks,
        indexing,
        diagonals,
        batchnorm,
        normalization,
        products,
        matrices,
        activation,
        reductions,
        losses,
        movement,
        pooling,
        arithmetic,
    ):
        if op in family.OPS:
            return family.make(op, config, rand, generated)

    if op in ("dot", "dot_staged"):
        staged = op == "dot_staged"
        n = (
            (10493 if staged else 1001)
            if config == "tail"
            else (65536 if staged else 2048)
        )
        return Case(
            {"x": rand(n), "y": rand(n)},
            ("x", "y"),
            fg.dot,
            torch.dot,
            lambda xs, ys, dy: fg.dot_backward(dy[0], *xs),
            generated_launches=2 if staged else 1,
        )

    if op == "addr":
        beta, alpha = -0.5, 0.75
        return Case(
            {"a": rand(rows, cols), "u": rand(rows), "v": rand(cols)},
            ("a", "u", "v"),
            lambda a, u, v: fg.addr(a, u, v, beta=beta, alpha=alpha),
            lambda a, u, v: torch.addr(a, u, v, beta=beta, alpha=alpha),
            lambda xs, ys, dy: fg.addr_backward(
                dy[0], xs[1], xs[2], beta=beta, alpha=alpha
            ),
        )

    if op in SAVED_UNARY:
        from importlib import import_module

        x = rand(rows, cols)
        if op in ("sqrt", "rsqrt", "reciprocal"):
            x = x.abs() + 0.25
        module = import_module(f"flag_gems.ops.{op}")
        if generated:
            vjp = getattr(module, op + "_primal_vjp")

            def backward(xs, ys, dy):
                return vjp(dy[0], xs[0], ys[0])

        else:
            hand = getattr(module, op + "_backward")

            def backward(xs, ys, dy):
                return hand(dy[0], ys[0])

        return Case({"x": x}, ("x",), getattr(fg, op), getattr(torch, op), backward)

    if op in WEIGHT_NORM:
        shape = (7, 11, 13) if config == "tail" else (16, 128, 64)
        if op == "wn_split":
            shape = (1041, 67) if config == "tail" else (4096, 256)
        elif op == "wn_last" and config == "dense":
            shape = (8, 64, 256)  # Stay on the unsplit path.
        dim = (
            0
            if op.endswith("first")
            else (1 if op.endswith("middle") else len(shape) - 1)
        )
        wshape = [n if i == dim else 1 for i, n in enumerate(shape)]
        axes = tuple(i for i in range(len(shape)) if i != dim)
        inputs = {"v": rand(*shape), "g": rand(*wshape)}

        def reference(v, g):
            norm = torch.linalg.vector_norm(v, dim=axes, keepdim=True)
            return v * g / norm, norm

        if op.startswith("wn_"):
            from flag_gems.ops._weight_norm import _forward, _backward

            def forward(v, g):
                out, norm = _forward(v, g, dim, True)
                return out, norm.reshape(wshape)

            def backward(xs, ys, dy):
                return _backward(*xs, ys[1].view(-1), dy[0], dim)

        else:
            if op == "weight_middle":
                from flag_gems.fused.weight_norm import (
                    weight_norm_except_dim as call,
                    weight_norm_except_dim_backward as vjp,
                )
            else:
                call, vjp = fg.weight_norm_interface, fg.weight_norm_interface_backward

            def forward(v, g):
                return call(v, g, dim)

            def backward(xs, ys, dy):
                return vjp(dy[0], *xs, ys[1], dim)

        return Case(
            inputs,
            ("v", "g"),
            forward,
            reference,
            backward,
            generated_launches=3 if op == "wn_split" else 1,
            replay_launches=2 if op == "wn_split" else 0,
        )

    if op in ("rms_norm", "rms_norm_loop"):
        from flag_gems.ops.rms_norm import rms_norm_forward, rms_norm_backward

        if op == "rms_norm_loop":
            rows, cols = (35, 4097) if config == "tail" else (128, 8192)
        eps = 0.002
        shape = (cols,)
        return Case(
            {"x": rand(rows, cols), "w": rand(cols)},
            ("x", "w"),
            lambda x, w: rms_norm_forward(x, shape, w, eps),
            lambda x, w: (
                F.rms_norm(x, shape, w, eps),
                torch.rsqrt(x.square().mean(-1) + eps),
            ),
            lambda xs, ys, dy: rms_norm_backward(
                dy[0], xs[0], ys[1], shape, xs[1], eps
            ),
            handwritten_launches=3 + int(dtype != torch.float32),
        )

    if op in FUSED_RMS:
        from flag_gems.ops._fused_rms_norm import (
            _fused_rms_norm_backward,
            _fused_rms_norm_forward,
        )

        eps = 0.002
        shape = (cols,)
        tensors = {"x": rand(rows, cols)}
        if op != "fused_rms_none":
            tensors["w"] = rand(cols)
        active = ("x", "w") if op == "fused_rms_all" else ("x",)
        mask = (True, "w" in active)

        def forward(x, w=None):
            return _fused_rms_norm_forward(x, shape, w, eps)

        def reference(x, w=None):
            return F.rms_norm(x, shape, w, eps), torch.rsqrt(x.square().mean(-1) + eps)

        def backward(xs, ys, dy):
            x, w = xs[0], xs[1] if len(xs) == 2 else None
            if generated:
                from flag_gems.ops._fused_rms_norm import _fused_rms_norm_vjp

                if w is None:
                    return _fused_rms_norm_vjp(dy[0], x, shape, ys[1], eps)
                grads = _fused_rms_norm_vjp(dy[0], x, shape, ys[1], eps, w, mask)
            else:
                grads = _fused_rms_norm_backward(dy[0], x, shape, ys[1], w, mask)
            return tuple(g for g in grads if g is not None)

        return Case(
            tensors,
            active,
            forward,
            reference,
            backward,
            handwritten_launches=2 if mask[1] else 1,
        )

    if op in RESIZE:
        dim = int(op[-2])
        exact = op.startswith("_")
        spatial = (5, 11, 17)[-dim:] if config == "tail" else (8, 64, 128)[-dim:]
        # The frozen 1D and 2D "exact" forward kernels implement legacy
        # rounding. Integer upsampling gives a common map in both directions.
        size = tuple(2 * length + (0 if exact and dim < 3 else 1) for length in spatial)
        mode = "nearest-exact" if exact else "nearest"
        forward = getattr(fg.ops, op)
        backward = getattr(fg.ops, op + "_backward")
        if generated and op == "upsample_nearest2d":
            from flag_gems.ops.upsample_nearest2d import nearest2d_primal_vjp

            def backward(dy, output_size, input_size):
                return nearest2d_primal_vjp(dy, input_size)

        if generated and op == "_upsample_nearest_exact1d":
            from flag_gems.ops._upsample_nearest_exact1d import (
                nearest_exact1d_primal_vjp,
            )

            def backward(dy, output_size, input_size):
                return nearest_exact1d_primal_vjp(dy, input_size)

        return Case(
            {"x": rand(2, 5, *spatial)},
            ("x",),
            lambda x: forward(x, size),
            lambda x: F.interpolate(x, size=size, mode=mode),
            lambda xs, ys, dy: backward(dy[0], size, xs[0].shape),
        )

    if op in UNARY:
        x = rand(rows, cols)
        if op.startswith("log"):
            x = x.abs() + 0.125
        else:
            # Include ties and both saturated branches of the hard activations.
            x[0, :7] = torch.tensor([-4, -3, -1, 0, 1, 3, 4], dtype=dtype)
        forward = getattr(fg, op)
        oracle = getattr(
            F if op.startswith("hard") or op in ("leaky_relu", "mish") else torch, op
        )
        backward = getattr(fg, op + "_backward")
        extra = (-1.0, 1.0) if op == "hardtanh" else ()
        return Case(
            {"x": x},
            ("x",),
            forward,
            oracle,
            lambda xs, ys, dy: backward(dy[0], xs[0], *extra),
        )

    if op in ("triu", "triu_batch"):
        x = rand(rows, cols) if op == "triu" else rand(3, rows, cols)
        return Case(
            {"x": x},
            ("x",),
            lambda x: fg.triu(x, -2),
            lambda x: torch.triu(x, -2),
            lambda xs, ys, dy: fg.triu_backward(dy[0], None, -2),
        )

    if op == "reflection_pad1d_copy":
        pad = (0, 0)
        return Case(
            {"x": rand(3, 5, cols)},
            ("x",),
            lambda x: fg.reflection_pad1d(x, pad),
            lambda x: F.pad(x, pad, "reflect"),
            lambda xs, ys, dy: fg.reflection_pad1d_backward(dy[0], xs[0], pad),
        )

    if op in PADDING:
        dim = int(op[-2])
        mode = "replicate" if op.startswith("replication") else "reflect"
        spatial = {1: (2 * cols + 1,), 2: (rows, cols), 3: (7, 11, 13)}[dim]
        if config == "dense":
            spatial = {1: (4096,), 2: (128, 256), 3: (16, 32, 64)}[dim]
        x = rand(3, 5, *spatial)
        pad = (1, 2, 3, 1, 2, 0)[: 2 * dim]
        # Only this backward API orders padding pairs from depth to width.
        backward_pad = (2, 0, 3, 1, 1, 2) if op == "reflection_pad3d" else pad
        return Case(
            {"x": x},
            ("x",),
            lambda x: getattr(fg, op)(x, pad),
            lambda x: F.pad(x, pad, mode),
            lambda xs, ys, dy: getattr(fg, op + "_backward")(
                dy[0], xs[0], backward_pad
            ),
            handwritten_launches=(
                2
                if op == "replication_pad2d"
                or (op == "replication_pad3d" and dtype != torch.float32)
                else 1
            ),
        )

    if op == "addcmul_dense":
        inputs = {k: rand(rows, cols) for k in ("x", "a", "b")}
        return autograd_case(
            inputs,
            tuple(inputs),
            lambda *xs: fg.addcmul(*xs, value=-0.75),
            lambda *xs: torch.addcmul(*xs, value=-0.75),
        )

    if op in ("addcdiv", "addcmul"):
        # Exercise the generated strided primal distinct from the NVIDIA
        # dense specialization of addcmul.
        a = rand(cols, rows).t() if op == "addcmul" else rand(rows, cols)
        b = rand(rows, cols).abs() + 0.5
        inputs = {"x": rand(rows, cols), "a": a, "b": b}
        return autograd_case(
            inputs,
            tuple(inputs),
            lambda *xs: getattr(fg, op)(*xs, value=-0.75),
            lambda *xs: getattr(torch, op)(*xs, value=-0.75),
        )

    if op == "trace":
        return Case(
            {"x": rand(rows, cols)},
            ("x",),
            fg.trace,
            torch.trace,
            lambda xs, ys, dy: fg.trace_backward(dy[0], list(xs[0].shape)),
        )

    if op in PACKED:
        x = rand(rows, 2 * cols)
        x[0, :3] = 0

        def oracle(x):
            a, b = x.chunk(2, dim=-1)
            gate = {
                "swiglu": F.silu,
                "geglu": lambda t: F.gelu(t, approximate="tanh"),
                "reglu": F.relu,
            }[op]
            return gate(a) * b

        return Case(
            {"x": x},
            ("x",),
            getattr(fg, op),
            oracle,
            lambda xs, ys, dy: getattr(fg, "d" + op)(dy[0], xs[0]),
        )

    if op == "threshold":
        x = rand(rows, cols)
        x[0, 0] = 0.25
        return Case(
            {"x": x},
            ("x",),
            lambda x: fg.threshold(x, 0.25, -3.0),
            lambda x: F.threshold(x, 0.25, -3.0),
            lambda xs, ys, dy: fg.threshold_backward(dy[0], xs[0], 0.25),
        )

    if op in ("gelu", "gelu_tanh"):
        approx = "tanh" if op == "gelu_tanh" else "none"
        return Case(
            {"x": rand(rows, cols)},
            ("x",),
            lambda x: fg.gelu(x, approximate=approx),
            lambda x: F.gelu(x, approximate=approx),
            lambda xs, ys, dy: fg.gelu_backward(dy[0], xs[0], approximate=approx),
        )

    if op in FUSED:
        x, y = rand(rows, cols), rand(rows, cols)
        if op == "silu_mul":
            forward = fg.silu_and_mul
            oracle = lambda x, y: F.silu(x) * y
        elif op == "silu_mul_clamp":
            x[0, 0] = y[0, 0] = 1.5
            y[1, 1] = -1.5
            forward = lambda x, y: fg.silu_and_mul_with_clamp(x, y, 1.5)
            oracle = lambda x, y: F.silu(x.clamp(max=1.5)) * y.clamp(-1.5, 1.5)
        else:
            approx = "tanh" if op == "gelu_tanh_mul" else "none"
            forward = lambda x, y: fg.gelu_and_mul(x, y, approx)
            oracle = lambda x, y: F.gelu(x, approximate=approx) * y
        return autograd_case({"x": x, "y": y}, ("x", "y"), forward, oracle)

    if op == "prelu":
        # One independent weight per element. The ATen helper returns the
        # unreduced weight contributions even when the primal broadcasts.
        x = rand(rows * cols)
        x[0] = 0
        return Case(
            {"x": x, "weight": rand(rows * cols)},
            ("x", "weight"),
            fg._prelu_kernel,
            lambda x, w: torch.where(x > 0, x, x * w),
            lambda xs, ys, dy: fg._prelu_kernel_backward(dy[0], *xs),
        )

    if op == "glu":
        return Case(
            {"x": rand(rows, 2 * cols)},
            ("x",),
            fg.glu,
            F.glu,
            lambda xs, ys, dy: fg.glu_backward(dy[0], xs[0]),
        )

    if op == "glu_jvp":
        if generated:
            from flag_gems.ops.glu import glu_with_jvp as joint
        else:

            def joint(x, dx):
                value = fg.glu(x)
                return value, fg.glu_jvp(value, x, dx, -1)

        return JointJVP({"x": rand(rows, 2 * cols)}, joint, F.glu)

    if op == "glu_backward_jvp":

        def glu_vjp(grad, x):
            _, pullback = torch.func.vjp(F.glu, x)
            return pullback(grad)[0]

        if generated:
            from flag_gems.ops.glu import glu_backward_with_jvp as joint
        else:

            def joint(grad, x, dgrad, dx):
                value = fg.glu_backward(grad, x)
                return value, fg.glu_backward_jvp(value, grad, x, dgrad, dx, -1)

        return JointJVP(
            {"grad": rand(rows, cols), "x": rand(rows, 2 * cols)}, joint, glu_vjp
        )

    raise KeyError(op)
