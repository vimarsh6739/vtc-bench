"""Comparisons along the final and interior axes."""

if __package__:
    from .contracts import Case, autograd_case
else:
    from contracts import Case, autograd_case

AXES = (
    "sum_inner",
    "sum_non_inner",
    "sum_multi",
    "mean_inner",
    "mean_non_inner",
    "mean_non_inner_vec",
    "mean_multi",
)
NAN_SUM = (
    "nansum_inner",
    "nansum_non_inner",
    "nansum_multi",
    "nansum_singleton",
    "nansum",
    "nansum_staged",
)
NAN_MEAN = ("nanmean_inner", "nanmean_non_inner", "nanmean", "nanmean_staged")
LSE = (
    "logsumexp",
    "logsumexp_wide",
    "logsumexp_non_inner",
    "logsumexp_strided",
    "logsumexp_multi",
)
VECTOR = (
    "vector_l2",
    "vector_l2_full",
    "vector_max",
    "vector_min",
    "vector_max_full",
    "vector_min_full",
    "vector_l1",
    "vector_l1_full",
)
PRODUCT = (
    "prod_inner",
    "prod_non_inner",
    "prod_rows",
    "prod_full",
    "prod_training",
    "prod_training_full",
)
SCANS = (
    "cumsum_rows",
    "cumsum_flat",
    "cumsum_axis",
    "cumsum_strided",
    "cumsum_column",
    "cumprod_rows",
    "cumprod_flat",
    "cumprod_axis",
)
VARIANCE = ("var", "var_full", "var_mean", "var_mean_interior", "var_mean_full")
STD = ("std_inner", "std_non_inner", "std_axes", "std_full")
STD_MEAN = (
    "std_mean_row",
    "std_mean_non_inner",
    "std_mean_strided",
    "std_mean_row_complex",
    "std_mean_non_inner_complex",
    "std_mean_strided_complex",
    "std_mean_full",
    "std_mean_full_half",
    "std_mean_full_complex",
)
SEGMENTS = tuple(
    f"segment_{layout}_{reduce}"
    for layout in ("offsets", "flat", "inner")
    for reduce in ("sum", "mean", "prod")
)
OPS = (
    "max_dim_rows",
    "max_dim_inner",
    "max_dim_merge",
    "max_dim_generic",
    "min_dim_rows",
    "min_dim_inner",
    "min_dim_merge",
    "min_dim_generic",
    "max",
    "min",
    "max_staged",
    "min_staged",
    "aminmax",
    "aminmax_full",
    "aminmax_legacy",
    "amax",
    "amax_full",
    "amin",
    "amin_full",
    *SEGMENTS,
    *STD_MEAN,
    *STD,
    *VARIANCE,
    *SCANS,
    *PRODUCT,
    *VECTOR,
    "norm",
    "norm_l1",
    "norm_strided",
    "norm_max",
    "linalg_norm",
    *LSE,
    "special_logsumexp",
    "special_logsumexp_non_inner",
    *NAN_MEAN,
    *NAN_SUM,
    *AXES,
    "sum",
    "mean",
    "masked_softmax",
    "masked_softmax_batch",
    "masked_softmax_source",
    "scaled_softmax",
    "softmax_inner",
    "softmax_non_inner",
    "log_softmax_inner",
    "log_softmax_non_inner",
)


def make(op, config, rand, generated):
    from importlib import import_module
    import torch

    if op.startswith(("max_dim_", "min_dim_")):
        key, route = op.split("_dim_")
        tail = config == "tail"
        dim = 1
        if route == "rows":
            x = rand(17, 73) if tail else rand(512, 1024)
        elif route == "inner":
            x = rand(11, 37, 7) if tail else rand(32, 256, 64)
        elif route == "merge":
            x = rand(7, 1285, 11) if tail else rand(8, 2048, 64)
        else:
            # Keep the reduced dimension last, but transpose the batch.
            x = (rand(7, 11, 73) if tail else rand(16, 32, 512)).transpose(0, 1)
            dim = 2
        x.select(dim, 2).fill_(32.0 if key == "max" else -32.0)
        x.select(dim, x.shape[dim] - 1).copy_(x.select(dim, 2))
        # Some rows have a unique winner away from the injected ties.
        x[1::2].select(dim, 2).zero_()
        mod = import_module("flag_gems.ops." + key)
        entry = getattr(mod, key + "_dim")

        def ref(a):
            return getattr(torch, key)(a, dim, True)

        def primal(a):
            return entry(a, dim, True)

        if route == "generic" and key == "max":
            # Its autograd wrapper first packs inputs. Exercise the original
            # generic forward and explicit saved-index API on both sides.
            from types import SimpleNamespace

            ctx = SimpleNamespace()

            def generic(a):
                return entry(a, dim, True, _ctx=ctx) if generated else primal(a)

            def vjp(xs, ys, dy):
                kw = {"_ctx": ctx} if generated else {}
                return mod.max_backward(dy[0], xs[0], *ys, dim, **kw)

            return Case({"x": x}, ("x",), generic, ref, vjp)
        merged = route == "merge"
        return autograd_case(
            {"x": x},
            ("x",),
            primal,
            ref,
            generated_launches=1 + int(merged),
            replay_launches=int(merged),
        )
    if op in ("max", "min", "max_staged", "min_staged"):
        key = op.split("_")[0]
        full = op.endswith("_staged")
        n = (
            (8195 if config == "tail" else 1048576)
            if full
            else (731 if config == "tail" else 4096)
        )
        x = rand(n)
        x[:2] = x[-1] = 32.0 if key == "max" else -32.0
        mod = import_module("flag_gems.ops." + key)
        return autograd_case(
            {"x": x},
            ("x",),
            getattr(mod, key),
            getattr(torch, key),
            handwritten_launches=2,
            generated_launches=2 if full else 1,
            replay_launches=int(full),
        )
    if op.startswith("aminmax"):
        import flag_gems as fg

        full = op != "aminmax"
        dim = None if full else 1
        x = rand(67, 73) if config == "tail" else rand(512, 1024)
        if full:
            x[0, :2], x[-1, -1] = 32.0, 32.0
            x[-1, :2], x[0, -1] = -32.0, -32.0
        else:
            x[::3, 0:2], x[::3, -1] = 32.0, 32.0
            x[1::3, 0:2], x[1::3, -1] = -32.0, -32.0
            x[2::7] = 0.0

        def oracle(a):
            return a.amin(dim), a.amax(dim)

        def primal(a):
            return fg._aminmax(a) if op == "aminmax_legacy" else fg.aminmax(a, dim)

        if generated:
            return autograd_case(
                {"x": x},
                ("x",),
                primal,
                oracle,
                differentiable=(0, 1),
                generated_launches=2 if full else 1,
                replay_launches=int(full),
            )
        return Case(
            {"x": x},
            ("x",),
            primal,
            oracle,
            lambda xs, ys, dy: fg.aminmax_backward(*dy, xs[0], *ys, dim),
            differentiable=(0, 1),
        )
    if op in ("amax", "amax_full", "amin", "amin_full"):
        key = op.split("_")[0]
        full = op.endswith("_full")
        dim = None if full else (1,)
        x = rand(67, 73) if config == "tail" else rand(512, 1024)
        high = -32.0 if key == "amin" else 32.0
        if full:
            # A 2:1 tie across two different tiles.
            x[0, :2], x[-1, -1] = high, high
        else:
            x[::3, 0:2], x[::3, -1] = high, high
        mod = import_module("flag_gems.ops." + key)
        data = {"x": x}

        def primal(a):
            return getattr(mod, key)(a, dim, False)

        def ref(a):
            return getattr(torch, key)(a, dim, False)

        if generated:
            return autograd_case(
                data,
                ("x",),
                primal,
                ref,
                generated_launches=2 if full else 1,
                replay_launches=int(full),
            )
        if __package__:
            from .compat import explicit_tuples
        else:
            from compat import explicit_tuples
        bwd = explicit_tuples(getattr(mod, key + "_backward"), key + "_backward_kernel")
        return Case(
            data,
            ("x",),
            primal,
            ref,
            lambda xs, ys, dy: bwd(dy[0], xs[0], ys[0], dim, False),
        )
    if op in SEGMENTS:
        import flag_gems as fg

        _, layout, kind = op.split("_")
        if layout == "offsets":
            n = 37 if config == "tail" else 256
            width = 19 if config == "tail" else 64
            lens = (
                torch.arange(n) % 9
                if config == "tail"
                else torch.full((n,), 8, dtype=torch.long)
            )
            indices = torch.cat([torch.zeros(1, dtype=torch.long), lens.cumsum(0)])
            shape = (int(indices[-1]), width)

            def opts(t):
                return dict(offsets=t, initial=0.75)

        else:
            width = 1 if layout == "flat" else (17 if config == "tail" else 64)
            length = 7 if config == "tail" else 8
            n = ((1 << 20) + width * length - 1) // (width * length)
            shape = (n * length, width)
            indices = torch.full((n,), length, dtype=torch.long)

            def opts(t):
                return dict(lengths=t)

        x = rand(*shape) * 0.125 + 0.875
        if kind == "prod":
            x[::37, :] = 0.0
        return Case(
            {"x": x, "index": indices},
            ("x",),
            lambda v, t: fg.segment_reduce(v, kind, **opts(t)),
            lambda v, t: torch.segment_reduce(v, kind, **opts(t)),
            lambda xs, ys, dy: fg._segment_reduce_backward(
                dy[0], ys[0], xs[0], kind, **opts(xs[1])
            ),
        )

    if op in STD_MEAN:
        mod = import_module("flag_gems.ops.std_mean")
        entry = mod.std_mean_correction_vtc if generated else mod.std_mean_correction
        complex_input = op.endswith("_complex")
        full = op.startswith("std_mean_full")
        tail = config == "tail"
        if full:
            dim = None
            shape = (41, 897) if tail else (128, 1024)
        elif "strided" in op:
            dim = (0, 2)
            shape = (3, 37, 13) if tail else (16, 128, 32)
        elif "non_inner" in op:
            dim = 1
            shape = (7, 17, 11) if tail else (32, 64, 128)
        else:
            dim = 1
            shape = (67, 73) if tail else (512, 1024)
        x = rand(*shape, *((2,) if complex_input else ())) + 0.5
        if not full and dim == 1:
            x[0] = 1.25

        def call(fn, x):
            a = torch.view_as_complex(x) if complex_input else x
            std, mean = fn(a, dim, correction=0.5, keepdim=True)
            if complex_input:
                mean = torch.view_as_real(mean)
            return std, mean

        # At unit scale, the FP16 quantization floor exceeds the test
        # tolerance for this long scalar reduction. Scale both seeds
        # on both sides before evaluating the FP64 reference.
        scale = 32.0 if full and not tail and x.dtype == torch.float16 else 1.0
        return autograd_case(
            {"x": x},
            ("x",),
            lambda x: call(entry, x),
            lambda x: call(torch.std_mean, x),
            cotangent_scale=scale,
            differentiable=(0, 1),
            generated_launches=2 if full else 1,
            replay_launches=int(full),
        )

    if op in STD:
        import math

        mod = import_module("flag_gems.ops.std")
        tail = config == "tail"
        dim = 1
        if op == "std_non_inner":
            shape = (11, 37, 13) if tail else (32, 128, 64)
        elif op == "std_axes":
            shape = (37, 9, 13) if tail else (128, 32, 32)
            dim = (1, 2)
        else:
            shape = (67, 73) if tail else (128, 1024)
            if op == "std_full":
                dim = None
        dims = (
            tuple(range(len(shape)))
            if dim is None
            else ((dim,) if isinstance(dim, int) else dim)
        )
        keep = [1 if d in dims else k for d, k in enumerate(shape)]
        count = math.prod(shape[d] for d in dims)
        x = rand(*shape)
        x[0] = 0.75
        saved = {}
        correction = 0.5

        def forward(x):
            if not generated:
                # The raw primal returns only std. The training VJP
                # expects a saved mean, produced outside backward.
                saved["mean"] = mod.std_mean_correction(x, dim, correction=correction)[
                    1
                ]
            return mod.std(x, dim, correction=correction)

        def reference(x):
            return torch.std(x, dim=dim, correction=correction)

        def backward(xs, ys, dy):
            if generated:
                return mod.std_primal_vjp(dy[0], xs[0], ys[0], dim, correction)
            return mod._std_backward_impl(
                xs[0], saved["mean"], ys[0], dy[0], None, keep, count - correction, 1
            )

        full = dim is None
        return Case(
            {"x": x},
            ("x",),
            forward,
            reference,
            backward,
            generated_launches=2 if full else 1,
            replay_launches=1 if full else 0,
        )

    if op in VARIANCE:
        dual = op.startswith("var_mean")
        name = "var_mean" if dual else "var"
        full = op.endswith("_full")
        axis = op.endswith("_interior")
        mod = import_module("flag_gems.ops." + name)
        dim = None if full else (1,)
        shape = (67, 73) if config == "tail" else (512, 1024)
        if full:
            shape = (67, 73) if config == "tail" else (32, 1024)
        if axis:
            shape = (11, 37, 13) if config == "tail" else (32, 128, 64)
        x = rand(*shape)
        x[0] = 0.75
        correction = 0.5

        def forward(x):
            return getattr(mod, name)(x, dim, correction=correction)

        def reference(x):
            return getattr(torch, name)(x, dim=dim, correction=correction)

        both = (0, 1) if dual else (0,)
        if dual and not generated:
            return autograd_case(
                {"x": x}, ("x",), forward, reference, differentiable=both
            )

        def backward(xs, ys, dy):
            if generated:
                return getattr(mod, name + "_primal_vjp")(*dy, xs[0], dim, correction)
            from flag_gems.ops.var_mean_backward import var_mean_backward

            return var_mean_backward(
                dy[0], torch.zeros_like(dy[0]), xs[0], dim, correction
            )

        return Case(
            {"x": x},
            ("x",),
            forward,
            reference,
            backward,
            differentiable=both,
            generated_launches=2 if full else 1,
            replay_launches=1 if full else 0,
        )

    if op in SCANS:
        import triton

        name, kind = op.split("_")
        mod = import_module("flag_gems.ops." + name)
        product = name == "cumprod"
        tail = config == "tail"
        dim = 1
        if kind == "flat":
            shape = (127,) if tail else (1024,)
            dim = 0
        elif kind == "axis":
            shape = (11, 37, 13) if tail else (32, 128, 64)
        else:
            shape = (67, 73) if tail else (512, 1024)
        x = rand(*shape)
        if kind in ("strided", "column"):
            x = x.t()
            dim = 0 if kind == "column" else 1
        if product:
            x = 1 + 0.01 * x
            x.select(dim, 3).mul_(-1)
            # Zero, one and two zero factors in different lanes.
            if kind == "flat":
                x[10] = 0
            elif kind == "axis":
                x[1, 7, 2] = 0
                x[3, 7:9, 1] = 0
            else:
                x[1, 7] = 0
                x[3, 7:9] = 0

        def forward(a):
            if kind == "flat":
                y = torch.empty_like(a)
                mod.scan_then_fan_col(a, y, a.numel(), torch.float32)
                return y
            if kind == "column":
                y = a.new_empty(a.shape)
                n, cols = a.shape
                mod._scan_column_major[(cols,)](
                    a, y, n, cols, triton.next_power_of_2(n)
                )
                return y
            return getattr(mod, name + "_wrapper")(a, dim)

        def backward(xs, ys, dy):
            if generated:
                args = [dy[0], xs[0]]
                if product:
                    args.append(ys[0])
                if kind in ("strided", "axis"):
                    args.append(dim)
                return getattr(mod, op + "_vjp")(*args)
            if product:
                return mod.cumprod_backward(dy[0], xs[0], dim, ys[0])
            from flag_gems.ops.cumsum_backward import cumsum_backward

            return cumsum_backward(dy[0], xs[0], dim)

        return Case(
            {"x": x}, ("x",), forward, lambda x: getattr(torch, name)(x, dim), backward
        )

    if op in PRODUCT:
        import triton

        mod = import_module("flag_gems.ops.prod")
        training = op.startswith("prod_training")
        full = op.endswith("_full")
        dim = None if full else 1
        if op == "prod_non_inner":
            shape = (11, 37, 13) if config == "tail" else (32, 128, 64)
        elif training or full:
            shape = (7, 487) if config == "tail" else (8, 1024)
            if op == "prod_training_full":
                shape = (13, 73) if config == "tail" else (16, 64)
            if training and not full:
                shape = (3, 2081) if config == "tail" else (16, 4096)
        else:
            shape = (67, 73) if config == "tail" else (512, 1024)
        x = 1.0 + 0.01 * rand(*shape)
        x[::2, 0] *= -1
        if not full:
            x[1, 7] = 0
            x[3 % shape[0], 7:9] = 0

        def oracle(a):
            return a.prod() if full else a.prod(dim)

        def primal(a):
            if op == "prod_rows":
                out = a.new_empty((a.shape[0],))
                grid = lambda meta: (triton.cdiv(a.shape[0], meta["BLOCK_M"]),)
                mod.prod_kernel[grid](a, out, *a.shape)
                return out
            return mod.prod(a) if full else mod.prod_dim(a, dim)

        if training and not generated:
            return autograd_case({"x": x}, ("x",), primal, oracle)
        saved = {}

        def forward(a):
            if training:
                return mod.reduce_values(a, dim, False, product=True)[0]
            if not generated:
                # Only training retains zero counts. Prepare the identical
                # metadata outside the manual VJP on the raw paths.
                saved["zeros"] = mod.reduce_values(a, dim, False, product=True)[2]
                saved["plan"] = mod.make_product_plan(a, dim, False)
            return primal(a)

        def backward(xs, ys, dy):
            a, y, g = xs[0], ys[0], dy[0]
            if not generated:
                return saved["plan"](a, g, y, saved["zeros"])
            if training:
                return mod.prod_primal_vjp(g, a, y, dim)
            if full:
                return mod.prod_full_vjp(g, a, y)
            if op == "prod_rows":
                return mod.prod_rows_vjp(g, a, y)
            return mod.prod_dim_primal_vjp(g, a, y, dim)

        stages = 2 if training or full else 1
        return Case(
            {"x": x},
            ("x",),
            forward,
            oracle,
            backward,
            generated_launches=stages,
            replay_launches=stages - 1,
        )

    if op == "linalg_norm":
        mod = import_module("flag_gems.ops.linalg_norm")
        if not generated:
            from flag_gems.ops.vector_norm import linalg_vector_norm_backward as manual
        x = rand(7, 13, 41) if config == "tail" else rand(16, 64, 128)
        x[0] = 0

        def backward(xs, ys, dy):
            if generated:
                return mod.linalg_norm_one_vjp(dy[0], xs[0], ys[0], 1)
            return manual(dy[0], xs[0], ys[0], 1, 1)

        return Case(
            {"x": x},
            ("x",),
            lambda x: mod.linalg_norm(x, 1, 1),
            lambda x: torch.linalg.norm(x, 1, 1),
            backward,
        )
    if op in ("norm", "norm_l1", "norm_strided", "norm_max"):
        mod = import_module("flag_gems.ops.norm")
        shape = (7, 13, 41) if config == "tail" else (16, 64, 128)
        p = 1 if op == "norm_l1" else (float("inf") if op == "norm_max" else 2)
        dim = None if op == "norm" else ((0, 2) if op == "norm_strided" else 2)
        x = rand(*shape)
        if op == "norm_max":
            x = x.clamp(-3, 3)
            x[:, :, 0] = 4
            x[::2, :, -1] = -4
        else:
            x[0] = 0

        def forward(x):
            return mod.norm(x, p, dim)

        def gold(x):
            return torch.linalg.vector_norm(x, p, dim)

        if generated:
            return Case(
                {"x": x},
                ("x",),
                forward,
                gold,
                lambda xs, ys, dy: mod.norm_primal_vjp(dy[0], xs[0], ys[0], p, dim),
                generated_launches=2,
                replay_launches=1,
            )
        return autograd_case(
            {"x": x},
            ("x",),
            forward,
            gold,
            handwritten_launches=2 if op == "norm_max" else 1,
        )
    if op in VECTOR:
        mod = import_module("flag_gems.ops.vector_norm")
        fn = mod.vector_norm_vtc if generated else mod.linalg_vector_norm
        p = {"l2": 2, "l1": 1, "max": float("inf"), "min": -float("inf")}[
            op.split("_")[1]
        ]
        full = op.endswith("_full")
        shape = (19, 73) if config == "tail" else (128, 256)
        x = rand(*shape)
        dim = None if full else 1
        if p == float("inf"):
            # Equal magnitudes, including unequal counts across tiles.
            x = x.clamp(-3.5, 3.5)
            x[:, 0] = 4
            x[::2, -1] = -4
        elif p == -float("inf"):
            x = x.abs() + 0.5
            x[:, 0] = 0.125
            x[::2, -1] = -0.125
        else:
            x[0] = 0
        return autograd_case(
            {"x": x},
            ("x",),
            lambda x: fn(x, p, dim),
            lambda x: torch.linalg.vector_norm(x, p, dim),
            generated_launches=2 if full else 1,
            replay_launches=int(full),
        )
    if op.startswith("special_logsumexp"):
        mod = import_module("flag_gems.ops.special_logsumexp")
        shape = (11, 17, 41) if config == "tail" else (16, 32, 128)
        axis = 1 if op.endswith("non_inner") else -1
        if generated:
            vjp = mod.special_logsumexp_primal_vjp
        else:
            from flag_gems.ops.logsumexp import logsumexp_backward as vjp
        return Case(
            {"x": rand(*shape)},
            ("x",),
            lambda x: mod.special_logsumexp(x, axis),
            lambda x: torch.special.logsumexp(x, axis),
            lambda xs, ys, dy: vjp(dy[0], xs[0], ys[0], axis),
        )
    if op in LSE:
        mod = import_module("flag_gems.ops.logsumexp")
        tail = config == "tail"
        shape, dim = {
            "logsumexp": ((67, 73) if tail else (512, 1024), -1),
            "logsumexp_wide": ((7, 2049) if tail else (32, 4096), 1),
            "logsumexp_non_inner": ((7, 13, 41) if tail else (32, 128, 64), 1),
            "logsumexp_strided": ((517, 11, 7) if tail else (1024, 32, 8), 1),
            "logsumexp_multi": ((7, 11, 13) if tail else (16, 64, 128), (0, 2)),
        }[op]
        fn = mod.logsumexp_vtc if generated else mod.logsumexp
        multi = op == "logsumexp_multi"
        return autograd_case(
            {"x": rand(*shape)},
            ("x",),
            lambda x: fn(x, dim),
            lambda x: torch.logsumexp(x, dim),
            generated_launches=2 if multi else 1,
            replay_launches=int(multi),
            # The frozen multi-axis backward copies CPU sizes and strides to CUDA.
            capture_graph=not multi,
        )
    if op in NAN_SUM + NAN_MEAN:
        name, _, kind = op.partition("_")
        m = import_module("flag_gems.ops." + name)
        fn = getattr(m, name + "_vtc" if generated else name)
        oracle = getattr(torch, name)
        tail = config == "tail"
        shape, dim = {
            "inner": ((67, 73) if tail else (512, 1024), -1),
            "non_inner": ((11, 37, 13) if tail else (32, 128, 64), 1),
            "multi": ((37, 9, 13) if tail else (512, 32, 32), (1, 2)),
            "singleton": ((11, 1, 37) if tail else (128, 1, 1024), 1),
            "": ((67, 73) if tail else (32, 1024), None),
            "staged": ((43, 1025) if tail else (512, 1024), None),
        }[kind]
        x = rand(*shape).abs()
        x.view(-1)[::17] = float("nan")
        staged = kind == "staged"
        return autograd_case(
            {"x": x},
            ("x",),
            lambda x: fn(x, dim),
            lambda x: oracle(x, dim),
            generated_launches=2 if staged else 1,
            replay_launches=int(staged),
        )
    if op.startswith("masked_softmax"):
        from flag_gems.ops._masked_softmax import _masked_softmax
        from flag_gems.ops._masked_softmax_backward import _masked_softmax_backward

        b, h, q, k = (2, 3, 17, 73) if config == "tail" else (4, 8, 128, 128)
        x = rand(b, h, q, k)
        dim = -1
        if op == "masked_softmax_batch":
            kind = 1
            mask = rand(b, k) > 0.25
            mask[:, 0] = False
        elif op == "masked_softmax_source":
            kind = 0
            mask = rand(q, k) > 0.25
            mask[:, 0] = False
        else:
            kind = 2
            mask = rand(*x.shape) > 0.25
            dim = 2
            mask.select(dim, 0).zero_()

        def expand(m):
            return (m[:, None, None, :] if kind == 1 else m).expand(x.shape)

        def forward(a, m):
            return _masked_softmax(a, m, dim, kind)

        def gold(a, m):
            return torch.softmax(a.masked_fill(expand(m), -torch.inf), dim)

        if generated:
            from flag_gems.ops._masked_softmax import masked_softmax_primal_vjp

            def backward(xs, ys, dy):
                return masked_softmax_primal_vjp(dy[0], *xs, ys[0], dim, kind)

        else:

            def backward(xs, ys, dy):
                return _masked_softmax_backward(dy[0], ys[0], expand(xs[1]), dim)

        return Case({"x": x, "mask": mask}, ("x",), forward, gold, backward)
    if op == "scaled_softmax":
        from flag_gems.ops.scaled_softmax import (
            scaled_softmax_forward,
            scaled_softmax_backward,
        )

        x = rand(*((1, 2, 11, 72) if config == "tail" else (2, 4, 128, 256)))
        scale = 0.75
        if generated:
            from flag_gems.ops.scaled_softmax import scaled_softmax_primal_vjp

            def backward(xs, ys, dy):
                return scaled_softmax_primal_vjp(dy[0], xs[0], scale)

        else:

            def backward(xs, ys, dy):
                return scaled_softmax_backward(dy[0], ys[0], scale)

        return Case(
            {"x": x},
            ("x",),
            lambda a: scaled_softmax_forward(a, scale),
            lambda a: torch.softmax(a * scale, -1),
            backward,
        )
    if op in AXES:
        name, _, kind = op.partition("_")
        tail = config == "tail"
        dim = 1
        if kind == "multi":
            # Consecutive trailing axes avoid an unrelated input packing launch.
            shape = (37, 9, 13) if tail else (512, 32, 32)
            dim = (1, 2)
        elif kind == "inner":
            shape = (67, 73) if tail else (512, 1024)
        elif kind == "non_inner_vec":
            shape = (3, 7, 1031) if tail else (8, 32, 2048)
        else:
            shape = (11, 37, 13) if tail else (32, 128, 64)
        fn = getattr(import_module("flag_gems.ops." + name), name + "_dim")
        oracle = getattr(torch, name)
        return autograd_case(
            {"x": rand(*shape)}, ("x",), lambda x: fn(x, dim), lambda x: oracle(x, dim)
        )
    if op in ("sum", "mean"):
        shape = (67, 73) if config == "tail" else (512, 1024)
        x = rand(*shape).abs()
        forward = getattr(import_module("flag_gems.ops." + op), op)
        return autograd_case(
            {"x": x}, ("x",), forward, getattr(torch, op), generated_launches=2
        )
    inner = "non_inner" not in op
    op_name = "log_softmax" if op.startswith("log_") else "softmax"
    module = import_module("flag_gems.ops." + op_name)
    if inner:
        shape = (67, 73) if config == "tail" else (512, 1024)
    else:
        shape = (11, 37, 13) if config == "tail" else (32, 128, 64)
    x = rand(*shape)
    x[0].zero_()
    forward = getattr(module, op_name)
    oracle = getattr(torch, op_name)
    if generated:
        reverse = getattr(module, op + "_vjp")

        def backward(xs, ys, dy):
            return reverse(dy[0], xs[0], ys[0], 1)

    else:
        reverse = getattr(module, op_name + "_backward")

        def backward(xs, ys, dy):
            return reverse(dy[0], ys[0], 1, x.dtype)

    return Case(
        {"x": x}, ("x",), lambda x: forward(x, 1), lambda x: oracle(x, 1), backward
    )
