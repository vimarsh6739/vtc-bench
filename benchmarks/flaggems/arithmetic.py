"""Pointwise arithmetic and reductions to broadcast shapes."""

if __package__:
    from .contracts import Case, JointVJP, autograd_case
else:
    from contracts import Case, JointVJP, autograd_case

OPS = (
    "fmod_ts",
    "fmod_inplace",
    "fmod_st",
    "fmod_inplace_scalar",
    "fmod_ts_double",
    "ldexp_inplace",
    "ldexp_inplace_double",
    "ldexp_inplace_complex",
    "ldexp_inplace_complex_double",
    "ldexp_inplace_integral_complex",
    "ldexp_inplace_integral_complex_double",
    "xlog1py",
    "xlog1py_ts",
    "xlog1py_st",
    "sub",
    "sub_st",
    "sub_ts",
    "sub_complex",
    "sub_complex_real",
    "sub_real_complex",
    "lerp_tensor",
    "lerp_head",
    "lerp_tail",
    "fill_tensor_value",
    "hopper_fill_tensor",
    "special_xlogy",
    "xlogy",
    "xlogy_ts",
    "xlogy_st",
    "fmod",
    "remainder",
    "remainder_ts",
    "remainder_st",
    "ldexp",
    "ldexp_double",
    "ldexp_complex",
    "ldexp_complex_double",
    "maximum",
    "maximum_strided",
    "maximum_scalar",
    "maximum_other",
    "minimum",
    "minimum_strided",
    "fmin",
    "fmax",
    "copysign",
    "copysign_scalar",
    "angle_real",
    "hypot",
    "clamp",
    "clamp_min",
    "clamp_max",
    "add",
    "nvidia_add",
    "rsub",
    "rsub_scalar",
    "where",
    "where_self",
    "div",
    "nan_to_num",
    "logaddexp",
    "logaddexp2",
)


def make(op, config, rand, generated):
    import flag_gems as fg
    import torch

    if op.startswith("xlog1py"):
        n = 2063 if config == "tail" else 16384
        args = {}
        if op != "xlog1py_st":
            args["x"] = rand(n)
            args["x"][::11] = 0.0
        if op != "xlog1py_ts":
            args["y"] = rand(n).abs() - 0.5

        def bind(fn):
            if op == "xlog1py_ts":
                return lambda x: fn(x, 0.75)
            if op == "xlog1py_st":
                return lambda y: fn(0.375, y)
            return fn

        return autograd_case(
            args,
            tuple(args),
            bind(fg.special_xlog1py),
            bind(torch.special.xlog1py),
            handwritten_launches={"xlog1py": 5, "xlog1py_ts": 2, "xlog1py_st": 3}[op],
            registered_ops=("mul", "mul_scalar", "add", "true_divide", "div"),
            capture_graph=op != "xlog1py_ts",
        )
    if op == "sub" or op.startswith("sub_"):
        from importlib import import_module

        mod = import_module("flag_gems.ops.sub")
        n = 2063 if config == "tail" else 16384
        if op == "sub_ts":

            def joint(x, g):
                if generated:
                    return mod.sub_scalar_value_and_vjp(x, 0.875, -0.625, g)
                x.requires_grad_()
                y = mod.sub(x, 0.875, alpha=-0.625)
                (dx,) = torch.autograd.grad(y, x, g)
                return y, dx

            return JointVJP(
                dict(x=rand(n)),
                ("x",),
                joint,
                lambda x: torch.sub(x, 0.875, alpha=-0.625),
            )
        enabled = ("mul", "mul_scalar")
        if op == "sub_st":
            return autograd_case(
                dict(other=rand(n)),
                ("other",),
                lambda y: mod.sub(0.875, y, alpha=-0.625),
                lambda y: torch.sub(y.new_tensor(0.875), y, alpha=-0.625),
                registered_ops=enabled,
            )
        if op == "sub":
            return autograd_case(
                dict(x=rand(n), y=rand(n)),
                ("x", "y"),
                lambda x, y: mod.sub(x, y, alpha=-0.625),
                lambda x, y: torch.sub(x, y, alpha=-0.625),
                registered_ops=enabled,
            )
        ac, bc = op != "sub_real_complex", op != "sub_complex_real"

        def call(fn):
            return lambda a, b: torch.view_as_real(
                fn(
                    torch.view_as_complex(a) if ac else a,
                    torch.view_as_complex(b) if bc else b,
                    alpha=0.625 - 0.375j,
                )
            )

        return autograd_case(
            dict(x=rand(n, 2) if ac else rand(n), y=rand(n, 2) if bc else rand(n)),
            ("x", "y"),
            call(mod.sub),
            call(torch.sub),
            registered_ops=enabled,
            capture_graph=False,
            kernel_scope=ac and bc,
        )
    if op.startswith("lerp_"):
        n = 2063 if config == "tail" else 16384
        args = dict(x=rand(n), y=rand(n))
        if op == "lerp_tensor":
            args["weight"] = rand(n)
            args["weight"][:3] = args["weight"].new_tensor([-0.5, 0, 0.5])
            return autograd_case(
                args,
                tuple(args),
                fg.lerp_tensor,
                torch.lerp,
                handwritten_launches=5,
                registered_ops=("mul", "rsub", "rsub_scalar", "sub"),
            )
        weight = 0.25 if op == "lerp_head" else 0.75
        return autograd_case(
            args,
            tuple(args),
            lambda x, y: fg.lerp_scalar(x, y, weight),
            lambda x, y: torch.lerp(x, y, weight),
            handwritten_launches=2,
            registered_ops=("mul", "mul_scalar"),
        )
    if op in ("fill_tensor_value", "hopper_fill_tensor"):
        from importlib import import_module

        mod = import_module(
            "flag_gems.ops.fill"
            if op == "fill_tensor_value"
            else "flag_gems.runtime.backend._nvidia.hopper.ops.fill"
        )
        n = 3017 if config == "tail" else 16384
        x = rand(n)
        args = dict(x=x, value=rand())
        if generated:
            cast = ("_copy_value_kernel_rank_1",)
            return Case(
                args,
                ("value",),
                mod.fill_tensor,
                torch.fill,
                lambda xs, ys, dy: mod.fill_tensor_value_vjp(dy[0]),
                handwritten_launches=2,
                preprocess=cast,
                postprocess=cast,
            )
        return autograd_case(
            args, ("value",), mod.fill_tensor, torch.fill, handwritten_launches=2
        )
    if op == "nvidia_add":
        from importlib import import_module

        mod = import_module("flag_gems.runtime.backend._nvidia.ops.add")
        n = 3257 if config == "tail" else 65536
        pullback = mod.add_vjp if generated else fg.add_backward
        return Case(
            {"x": rand(n), "y": rand(n)},
            ("x", "y"),
            mod.add,
            torch.add,
            lambda xs, ys, dy: pullback(dy[0]),
        )
    if op.startswith("xlogy") or op == "special_xlogy":
        n = 2057 if config == "tail" else 16384
        x = rand(n)
        y = rand(n).abs() + 0.5
        x[:3] = x.new_tensor([0.0, -1.0, 2.0])
        if op in ("xlogy", "special_xlogy"):
            if op == "special_xlogy" and not generated:
                return Case(
                    dict(x=x, y=y),
                    ("x", "y"),
                    fg.special_xlogy,
                    torch.xlogy,
                    lambda xs, ys, dy: fg.xlogy_backward(dy[0], *xs),
                    handwritten_launches=2,
                )
            return autograd_case(
                dict(x=x, y=y),
                ("x", "y"),
                getattr(fg, op),
                torch.xlogy,
                handwritten_launches=2,
            )
        left = op.endswith("_st")
        if left:
            x = x.new_tensor(-0.75)
        else:
            y = y.new_tensor(1.75)
        inputs = dict(x=x, y=y)

        def primal(x, y):
            return (
                fg.xlogy_scalar_tensor(-0.75, y)
                if left
                else fg.xlogy_tensor_scalar(x, 1.75)
            )

        active = ("y",) if left else ("x",)
        if generated:
            return autograd_case(inputs, active, primal, torch.xlogy)
        from flag_gems.ops.xlogy_backward import _operand_grad

        def hand(xs, ys, dy):
            return (_operand_grad(dy[0], *xs, dy[0].shape, not left),)

        return Case(inputs, active, primal, torch.xlogy, hand)
    if op in (
        "fmod_inplace",
        "fmod_inplace_scalar",
        "fmod_st",
        "fmod_ts",
        "fmod_ts_double",
    ):
        return _other_fmod(op, config, rand, generated)

    if op == "fmod" or op.startswith("remainder"):
        n = 2057 if config == "tail" else 16384
        x = rand(n)
        y = rand(n)
        y = torch.where(y < 0, y - 0.5, y + 0.5)
        x[:6] = x.new_tensor([0.625, 0.0, -1.0, -2.0, 1.0, 3.0])
        y[:6] = y.new_tensor([0.125, -1.0, -1.0, 1.0, 0.25, -0.75])
        if op == "fmod":
            return autograd_case(dict(x=x, y=y), ("x", "y"), fg.fmod_tensor, torch.fmod)
        if op == "remainder":
            return autograd_case(
                dict(x=x, y=y), ("x", "y"), fg.remainder, torch.remainder
            )
        left = op.endswith("_st")
        if left:
            x = x.new_tensor(1.75)
        else:
            y = y.new_tensor(-0.75)

        def primal(x, y):
            return fg.remainder(1.75, y) if left else fg.remainder(x, -0.75)

        inputs = dict(x=x, y=y)
        active = ("y",) if left else ("x",)
        if generated:
            return autograd_case(
                inputs, active, primal, torch.remainder, kernel_scope=False
            )

        def fused(xs, ys, dy):
            return (fg.remainder_backward(dy[0], *xs)[int(left)],)

        # The frozen fused entry computes both partials. The public
        # scalar-divisor bridge passes its cotangent through on the host.
        return Case(inputs, active, primal, torch.remainder, fused, kernel_scope=False)
    if op.startswith("ldexp_inplace"):
        return _ldexp_overwrite(op, config, rand, generated)

    if op.startswith("ldexp"):
        n = 137 if config == "tail" else 4096
        y = rand(n)
        if "complex" in op:
            x = rand(n, 2)

            def operator(fn):
                return lambda a, b: torch.view_as_real(fn(torch.view_as_complex(a), b))

            return autograd_case(
                dict(x=x, exponent=y),
                ("x",),
                operator(fg.ldexp),
                operator(torch.ldexp),
                handwritten_launches=7,
                preprocess=("_flat_copy_kernel", "zeros_kernel"),
                kernel_scope=False,
            )
        x = rand(n)
        x[::11] = 0.0
        x[1::11] = -0.0
        casts = (
            ("_copy_kernel_kernel_rank_1",)
            if x.dtype in (torch.float16, torch.bfloat16)
            else ()
        )
        return autograd_case(
            dict(x=x, exponent=y),
            ("x", "exponent"),
            fg.ldexp,
            torch.ldexp,
            kernel_scope=False,
            preprocess=casts * 3,
            postprocess=casts * 2,
        )
    shape = (67, 73) if config == "tail" else (512, 1024)
    x = rand(*shape)
    y = rand(*shape)
    args = {"x": x, "y": y}
    active = ("x", "y")
    if op.startswith(("maximum", "minimum")) or op in ("fmin", "fmax"):
        x[:, 0] = -0.0
        y[:, 0] = 0.0
        y[:, 1] = x[:, 1]
        if op == "maximum_scalar":
            # Call the original wrapped-CPU-scalar overload. The independent
            # handwritten self VJP takes a passive rank-zero CUDA operand.
            scalar = torch.tensor(0.5, dtype=x.dtype)
            x[::2, 2] = 0.5
            if generated:
                return autograd_case(
                    {"x": x, "threshold": scalar},
                    ("x",),
                    lambda a, _: fg.maximum(a, scalar),
                    torch.maximum,
                )
            return Case(
                {"x": x, "threshold": scalar},
                ("x",),
                lambda a, _: fg.maximum(a, scalar),
                torch.maximum,
                lambda xs, ys, dy: fg.maximum_backward(dy[0], *xs, (True, False))[0],
            )
        if op.endswith(("_strided", "_other")):
            args = {"x": x.t(), "y": y.t()}
        key = op.split("_")[0]
        return autograd_case(
            args,
            ("y",) if op == "maximum_other" else active,
            getattr(fg, key),
            getattr(torch, key),
            handwritten_launches=2 if op == "minimum_strided" else 1,
        )
    if op == "angle_real":
        bwd = fg.angle_backward
        if not generated:
            if __package__:
                from .compat import explicit_tuples
            else:
                from compat import explicit_tuples
            bwd = explicit_tuples(bwd, "angle_backward_kernel")
        x[0, 0] = 0.0
        return Case(
            {"x": x},
            ("x",),
            fg.angle,
            torch.angle,
            lambda xs, ys, dy: bwd(dy[0], xs[0]),
        )
    if op == "copysign":
        x[:, 0] = 0.0
        y[0, 0] = -0.0
        return autograd_case(args, active, fg.copysign, torch.copysign)
    if op == "copysign_scalar":
        x[0, :2] = 0.0
        return autograd_case(
            {"x": x},
            ("x",),
            lambda a: fg.copysign(a, -0.0),
            lambda a: torch.copysign(a, -0.0),
        )
    if op == "hypot":
        y[::8, :] = x[::8, :].abs() + 0.25
        x[::8, :] = -y[::8, :]
        y[(x == 0) & (y == 0)] = 1.0
        return autograd_case(
            args, active, fg.hypot, torch.hypot, handwritten_launches=2
        )
    if op in ("clamp", "clamp_min", "clamp_max"):
        x[0, :3] = torch.tensor([-0.5, 0.0, 0.5], dtype=x.dtype)
        bounds = {"clamp": (-0.5, 0.5), "clamp_min": (-0.5,), "clamp_max": (0.5,)}[op]
        return autograd_case(
            {"x": x},
            ("x",),
            lambda a: getattr(fg, op)(a, *bounds),
            lambda a: getattr(torch, op)(a, *bounds),
        )
    if op == "nan_to_num":
        x[0, 0:3] = torch.tensor(
            [float("nan"), float("inf"), -float("inf")], dtype=x.dtype
        )
        if generated:
            from flag_gems.ops.nan_to_num import nan_to_num_primal_vjp

            return Case(
                {"x": x.t()},
                ("x",),
                lambda a: fg.nan_to_num(a, -0.5, 2.0, -2.0),
                lambda a: torch.nan_to_num(a, -0.5, 2.0, -2.0),
                lambda xs, ys, dy: nan_to_num_primal_vjp(dy[0], xs[0], -0.5, 2.0, -2.0),
            )
        return autograd_case(
            {"x": x.t()},
            ("x",),
            lambda a: fg.nan_to_num(a, -0.5, 2.0, -2.0),
            lambda a: torch.nan_to_num(a, -0.5, 2.0, -2.0),
        )
    if op in ("logaddexp", "logaddexp2"):
        y[::4, :] = x[::4, :]
        return autograd_case(args, active, getattr(fg, op), getattr(torch, op))
    if op == "div":
        from flag_gems.ops.div_backward import DivFunction

        args["y"] = y.sign().masked_fill(y == 0, 1) * (0.5 + y.abs())
        return autograd_case(args, active, DivFunction.apply, torch.div)
    if op in ("where", "where_self"):
        data = {"mask": rand(*shape) > 0.25, **args}
        if op == "where":
            return autograd_case(
                data, active, fg.where_self, torch.where, handwritten_launches=2
            )
        if generated:
            from flag_gems.ops.where import where_primal_vjp

            def backward(xs, ys, dy):
                return where_primal_vjp(dy[0], xs[0], (1,))

        else:
            from flag_gems.ops.where_backward import _operand_grad, _operand_meta

            def backward(xs, ys, dy):
                return _operand_grad(dy[0], xs[0], _operand_meta(xs[1]), swap=False)

        return Case(data, ("x",), fg.where_self, torch.where, backward)
    if op == "rsub_scalar":
        return autograd_case(
            {"x": x},
            ("x",),
            lambda x: fg.rsub_scalar(x, 1.75, alpha=-0.75),
            lambda x: torch.rsub(x, 1.75, alpha=-0.75),
        )

    fn = {"add": fg.add, "rsub": fg.rsub_tensor}[op]
    oracle = getattr(torch, op)
    return autograd_case(
        args,
        active,
        lambda x, y: fn(x, y, alpha=-0.75),
        lambda x, y: oracle(x, y, alpha=-0.75),
    )


def _ldexp_overwrite(op, config, rand, generated):
    from importlib import import_module
    import torch

    m = import_module("flag_gems.ops.ldexp_")
    n = 137 if config == "tail" else 4096
    integer = "integral" in op
    cx = "complex" in op
    x = rand(n, 2) if cx else rand(n)
    x[::11] = 0.0
    x[1::11] = -0.0
    e = torch.arange(n, dtype=torch.int32) % 9 - 4 if integer else rand(n)
    name = op.removeprefix("ldexp_inplace").strip("_") or "real"

    def forward(a, b):
        if cx:
            return torch.view_as_real(m.ldexp_(torch.view_as_complex(a.clone()), b))
        return m.ldexp_(a.clone(), b)

    def oracle(a, b):
        if cx:
            return torch.view_as_real(torch.ldexp(torch.view_as_complex(a), b.double()))
        return torch.ldexp(a, b)

    def backward(xs, ys, dy):
        a, b = xs
        g = dy[0]
        if generated:
            pullback = getattr(m, name + "_vjp")
            if not cx:
                return pullback(g, a, b)
            return torch.view_as_real(pullback(torch.view_as_complex(g), b))
        from flag_gems.ops.ldexp import ldexp_backward

        if cx:
            z, _ = ldexp_backward(torch.view_as_complex(g), torch.view_as_complex(a), b)
            return torch.view_as_real(z)
        return ldexp_backward(g, a, b)

    casts = (
        ("_copy_kernel_kernel_rank_1",)
        if not cx and x.dtype in (torch.float16, torch.bfloat16)
        else ()
    )
    return Case(
        dict(x=x, exponent=e),
        ("x",) if cx else ("x", "exponent"),
        forward,
        oracle,
        backward,
        handwritten_launches=7 if cx else 1,
        kernel_scope=False,
        preprocess=(
            ("_flat_copy_kernel", "zeros_kernel") if cx and not integer else casts * 3
        ),
        postprocess=casts * 2,
    )


def _other_fmod(op, config, rand, generated):
    from importlib import import_module
    import torch

    m = import_module("flag_gems.ops.fmod_")
    orig = import_module("flag_gems.ops.fmod")
    n = 2057 if config == "tail" else 16384
    x = rand(n)
    x[:8] = x.new_tensor([0.625, 0.0, -0.0, -1.0, -2.0, 1.0, 3.0, -0.75])
    if op in ("fmod_inplace_scalar", "fmod_ts", "fmod_ts_double"):
        inplace = op == "fmod_inplace_scalar"

        def joint(t, g):
            if generated:
                return (m if inplace else orig).scalar_value_vjp(g, t, -0.75)
            val = m.fmod_(t.clone(), -0.75) if inplace else orig.fmod_scalar(t, -0.75)
            return val, orig._FmodScalar.backward(None, g)[0]

        return JointVJP(dict(x=x), ("x",), joint, lambda t: torch.fmod(t, -0.75))
    y = rand(n)
    y = torch.where(y < 0.0, y - 0.5, y + 0.5)
    if y.dtype in (torch.float16, torch.bfloat16):
        # Distinguish storage rounding in the original VJP from tensor
        # promotion before division. Keep the quotient exactly representable.
        y = y.sign() * torch.exp2(y.abs().floor().clamp(max=4) - 2)
    if op == "fmod_st":
        x = x.new_tensor(1.75)

        def backward(xs, ys, dy):
            if generated:
                return m.divisor_vjp(dy[0], 1.75, xs[1])
            return orig.fmod_other_grad(dy[0], *xs)

        return Case(
            dict(x=x, y=y), ("y",), lambda t, b: m.fmod(1.75, b), torch.fmod, backward
        )
    y[:8] = y.new_tensor([0.125, -1.0, 1.0, -1.0, 1.0, 0.25, -0.75, -0.25])

    def backward(xs, ys, dy):
        if generated:
            return m.tensor_vjp(dy[0], *xs)
        # Use the original backward callback and check both returned values.
        from types import SimpleNamespace

        ctx = SimpleNamespace(saved_tensors=xs, needs_input_grad=(True, True))
        return orig._FmodTensor.backward(ctx, dy[0])

    return Case(
        dict(x=x, y=y),
        ("x", "y"),
        lambda t, b: m.fmod_(t.clone(), b),
        torch.fmod,
        backward,
    )
