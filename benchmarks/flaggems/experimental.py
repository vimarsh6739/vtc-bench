"""Alternative CUDA primals with the same cotangent contracts as the generic ops."""

from importlib import import_module

if __package__:
    from .contracts import Case, JointVJP
else:
    from contracts import Case, JointVJP


OPS = (
    "experimental_multiply",
    "experimental_multiply_left",
    "experimental_multiply_right",
    "experimental_multiply_scalar",
    "experimental_logaddexp2",
    "experimental_xlogy",
    "experimental_xlogy_ts",
    "experimental_xlogy_st",
    "experimental_xlogy_inplace",
    "experimental_xlogy_right_inplace",
    "experimental_xlogy_scalar_inplace",
    "experimental_xlog1py",
    "experimental_xlog1py_ts",
    "experimental_xlog1py_st",
    "experimental_arctanh",
    "experimental_sigmoid",
    "experimental_silu",
    "experimental_softplus",
    "experimental_threshold",
    "experimental_erfinv",
    "experimental_trunc",
    "experimental_frac",
    "experimental_frac_double",
    "experimental_trunc_double",
    "frac",
    "trunc",
    "experimental_cos_inplace",
    "experimental_sin_inplace",
    "experimental_cosh_inplace",
    "experimental_neg_inplace",
    "experimental_rad2deg_inplace",
    "experimental_log2_inplace",
    "experimental_log10_inplace",
    "experimental_rsqrt_inplace",
    "experimental_relu_inplace",
    "experimental_leaky_relu_inplace",
    "experimental_threshold_inplace",
    "experimental_sigmoid_inplace",
    "experimental_silu_inplace",
    "experimental_sinc_inplace",
    "experimental_gelu_inplace",
    "experimental_erf_inplace",
    "experimental_erfinv_inplace",
    "experimental_exp_inplace",
    "experimental_gelu_tanh_inplace",
)


def make(op, config, rand, generated):
    import flag_gems as fg
    import torch
    import torch.nn.functional as F

    if op.startswith(
        ("experimental_multiply", "experimental_xlog", "experimental_logaddexp2")
    ):
        return _binary(op.removeprefix("experimental_"), config, rand, generated)

    inplace = op.endswith("_inplace")
    name = (
        op.removeprefix("experimental_")
        .removesuffix("_inplace")
        .removesuffix("_tanh")
        .removesuffix("_double")
    )
    experimental = op.startswith("experimental_")
    suffix = "_" if inplace else ""
    prefix = "flag_gems.experimental_ops." if experimental else "flag_gems.ops."
    mod = import_module(prefix + name + (suffix if experimental else "_"))
    forward = getattr(mod, name + suffix)
    tail = config == "tail"
    size = (47 if tail else 128) if name == "exp" else (3241 if tail else 16384)
    x = rand(size)
    x[:7] = x.new_tensor([0.0, -0.0, 0.25, -0.5, 1.0, 2.0, -2.0])
    if name in ("log2", "log10", "rsqrt"):
        x = x.abs() + 0.25
    if name in ("erfinv", "arctanh"):
        x = x.tanh() * 0.875
        x[:4] = x.new_tensor([0.0, -0.0, 0.0001, -0.0001])
    if name == "sinc":
        x = (x * 64).round() / 64
    oracle = (
        getattr(F, name)
        if name in ("relu", "gelu", "silu", "leaky_relu", "threshold", "softplus")
        else getattr(torch, name)
    )
    params = {}
    if name == "leaky_relu":
        params = dict(negative_slope=0.125)
    if name == "threshold":
        params = dict(threshold=0.25, value=-1.25)
    if name == "gelu":
        params = dict(approximate="tanh" if "_tanh_" in op else "none")

    if name == "softplus":
        params = dict(beta=1.5, threshold=3.0)
    if name == "frac":

        def joint(x, g):
            if generated:
                if experimental:
                    return mod.value_and_vjp(g, x)
                return mod.frac_value_and_vjp(x, g)
            # The handwritten autograd callback has no saved state.
            from flag_gems.ops.frac_ import FracFunction

            return forward(x), FracFunction.backward(None, g)

        return JointVJP(dict(x=x), ("x",), joint, oracle)

    def backward(xs, ys, dy):
        g = dy[0]
        point = xs[0]
        if generated and experimental:
            if inplace:
                return mod.inplace_vjp(g, point, **params)
            if name == "sigmoid":
                return mod.primal_vjp(g, point, ys[0])
            return mod.primal_vjp(g, point, **params)
        if name == "arctanh":
            from flag_gems.ops.atanh import _atanh_backward

            return _atanh_backward(point, g)
        if name == "trunc":
            from flag_gems.ops.trunc_backward import trunc_backward

            return trunc_backward(g, point)
        if name == "neg":
            from flag_gems.ops.neg import _make_negative_backward

            return _make_negative_backward(point)(g)
        if name == "exp":
            from flag_gems.ops.linalg_matrix_exp import linalg_matrix_exp_backward

            # A batch of 1x1 matrices is the elementwise exponential.
            return linalg_matrix_exp_backward(
                point.view(-1, 1, 1), g.view(-1, 1, 1)
            ).view_as(point)
        if name == "threshold":
            return fg.threshold_backward(g, point, params["threshold"])
        if name in ("relu", "rsqrt", "sigmoid"):
            point = ys[0]
        return getattr(fg, name + "_backward")(g, point, **params)

    return Case(
        dict(x=x),
        ("x",),
        lambda x: forward(x.clone() if inplace else x, **params),
        lambda x: oracle(x, **params),
        backward,
        handwritten_launches=3 if name == "exp" else 1,
        capture_graph=not (name == "threshold" and inplace),
    )


def _binary(op, config, rand, generated):
    from types import SimpleNamespace
    import torch
    import flag_gems as fg

    size = 2057 if config == "tail" else 16384
    x = rand(size)
    x[::11] = 0.0
    y = rand(size)
    both = (True, True)
    active = ("x", "y")
    if op.startswith("multiply"):
        if __package__:
            from .products import frozen_mul_backward
        else:
            from products import frozen_mul_backward
        mod = import_module("flag_gems.experimental_ops.multiply")
        scalar = op.endswith("_scalar")
        if not generated:
            hand = frozen_mul_backward()
        if scalar:
            y = x.new_tensor(-0.625)
        needs = (not op.endswith("_right"), not scalar and not op.endswith("_left"))

        def multiply(x, y):
            if scalar:
                return mod.multiply_Scalar(x, -0.625)
            return mod.multiply_Tensor(x, y)

        def mul_backward(xs, ys, dy):
            if generated and scalar:
                return mod.scalar_vjp(dy[0], xs[0], -0.625)
            fn = mod.tensor_vjp if generated else hand
            grads = fn(dy[0], *xs, needs)
            return tuple(g for g in grads if g is not None)

        return Case(
            dict(x=x, y=y),
            tuple(n for n, on in zip(active, needs) if on),
            multiply,
            torch.mul,
            mul_backward,
        )
    if op == "logaddexp2":
        mod = import_module("flag_gems.experimental_ops.logaddexp2")
        y[::3] = x[::3]
        fn = (
            mod.primal_vjp
            if generated
            else import_module("flag_gems.ops.logaddexp2").logaddexp2_backward
        )
        return Case(
            dict(x=x, y=y),
            active,
            mod.logaddexp2,
            torch.logaddexp2,
            lambda xs, ys, dy: fn(dy[0], *xs),
        )

    ts = op.endswith(("_ts", "_scalar_inplace"))
    st = op.endswith("_st")
    y = y.abs() + (-0.5 if op.startswith("xlog1py") else 0.5)
    fixed_y = 0.75 if op.startswith("xlog1py") else 1.75
    fixed_x = -0.375
    if ts:
        y = x.new_tensor(fixed_y)
    if st:
        x = y.new_tensor(fixed_x)
    needs = (not st and not op.endswith("_right_inplace"), not ts)
    names = tuple(n for n, on in zip(active, needs) if on)
    if op.startswith("xlog1py"):
        mod = import_module("flag_gems.experimental_ops.special_xlog1py")
        forward = mod.special_xlog1py
        if ts:
            forward = lambda a, b: mod.special_xlog1py_other_scalar(a, fixed_y)
        if st:
            forward = lambda a, b: mod.special_xlog1py_self_scalar(fixed_x, b)

        def plus_backward(xs, ys, dy):
            if generated:
                got = mod.primal_vjp(dy[0], *xs, needs)
            else:
                from flag_gems.ops.special_xlog1py import _SpecialXlog1Py

                # Recreate the original callback's context without launching
                # a different generic primal.
                ctx = SimpleNamespace(
                    A_is_tensor=not st,
                    B_is_tensor=not ts,
                    saved_tensors=tuple(t for t, on in zip(xs, needs) if on),
                    needs_input_grad=needs,
                    A_scalar=fixed_x if st else None,
                    B_scalar=fixed_y if ts else None,
                )
                got = _SpecialXlog1Py.backward(ctx, dy[0])
            return tuple(g for g in got if g is not None)

        return Case(
            dict(x=x, y=y),
            names,
            forward,
            torch.special.xlog1py,
            plus_backward,
            handwritten_launches=2 if ts else 3 if st else 5,
            registered_ops=("mul", "mul_scalar", "add", "true_divide", "div"),
            capture_graph=not ts,
        )
    inplace = op.endswith("_inplace")
    mod = import_module("flag_gems.experimental_ops.xlogy" + ("_" if inplace else ""))

    def weighted_log(a, b):
        if inplace:
            if ts:
                return mod.xlogy__Scalar_Other(a.clone(), fixed_y)
            return mod.xlogy__Tensor(a.clone(), b)
        if ts:
            return mod.xlogy_Scalar_Other(a, fixed_y)
        if st:
            return mod.xlogy_Scalar_Self(fixed_x, b)
        return mod.xlogy_Tensor(a, b)

    def weighted_backward(xs, ys, dy):
        if generated:
            if inplace and ts:
                return mod.scalar_vjp(dy[0], xs[0], fixed_y)
            fn = mod.tensor_vjp if inplace else mod.primal_vjp
            return tuple(g for g in fn(dy[0], *xs, needs) if g is not None)
        if needs == both:
            return fg.xlogy_backward(dy[0], *xs)
        from flag_gems.ops.xlogy_backward import _operand_grad

        return _operand_grad(dy[0], *xs, dy[0].shape, needs[0])

    return Case(
        dict(x=x, y=y),
        names,
        weighted_log,
        torch.xlogy,
        weighted_backward,
        handwritten_launches=sum(needs),
    )
