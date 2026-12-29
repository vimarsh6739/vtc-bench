"""Alternative CUDA primals with the same cotangent contracts as the generic ops."""

from importlib import import_module

if __package__:
    from .contracts import Case
else:
    from contracts import Case


OPS = (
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

    name = (
        op.removeprefix("experimental_").removesuffix("_inplace").removesuffix("_tanh")
    )
    mod = import_module("flag_gems.experimental_ops." + name + "_")
    forward = getattr(mod, name + "_")
    tail = config == "tail"
    size = (47 if tail else 128) if name == "exp" else (3241 if tail else 16384)
    x = rand(size)
    x[:7] = x.new_tensor([0.0, -0.0, 0.25, -0.5, 1.0, 2.0, -2.0])
    if name in ("log2", "log10", "rsqrt"):
        x = x.abs() + 0.25
    if name == "erfinv":
        x = x.tanh() * 0.875
        x[:4] = x.new_tensor([0.0, -0.0, 0.0001, -0.0001])
    if name == "sinc":
        x = (x * 64).round() / 64
    oracle = (
        getattr(F, name)
        if name in ("relu", "gelu", "silu", "leaky_relu", "threshold")
        else getattr(torch, name)
    )
    params = {}
    if name == "leaky_relu":
        params = dict(negative_slope=0.125)
    if name == "threshold":
        params = dict(threshold=0.25, value=-1.25)
    if name == "gelu":
        params = dict(approximate="tanh" if "_tanh_" in op else "none")

    def backward(xs, ys, dy):
        g = dy[0]
        point = xs[0]
        if generated:
            return mod.inplace_vjp(g, point, **params)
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
        lambda x: forward(x.clone(), **params),
        lambda x: oracle(x, **params),
        backward,
        handwritten_launches=3 if name == "exp" else 1,
        capture_graph=name != "threshold",
    )
