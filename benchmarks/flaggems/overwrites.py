"""Real generic overwrites. Evaluate each derivative at the original point."""

from importlib import import_module

if __package__:
    from .contracts import Case
else:
    from contracts import Case

OPS = (
    "arctanh_inplace",
    "atanh_inplace",
    "asinh_inplace",
    "log1p_inplace",
    "log_inplace",
    "logit_inplace",
    "hardsigmoid_inplace",
    "hardswish_inplace",
    "hardtanh_inplace",
    "threshold_inplace",
    "digamma_inplace",
    "i0_inplace",
    "floor_inplace",
    "sgn_inplace",
    "acosh_inplace",
    "atanh_inplace_double",
    "arctanh_inplace_double",
    "asinh_inplace_double",
    "hardtanh_inplace_double",
    "sgn_inplace_double",
)


def make(op, config, rand, generated):
    import torch
    import torch.nn.functional as F
    import flag_gems as fg

    name = op.removesuffix("_double").removesuffix("_inplace")
    x = rand(4203 if config == "tail" else 65536)

    x[:9] = x.new_tensor([-4.0, -3.0, -1.0, -0.0, 0.0, 0.25, 1.0, 3.0, 4.0])
    if name in ("arctanh", "atanh"):
        x = x.tanh() * 0.875
    if name == "acosh":
        x = x.abs() + 1.25
    if name == "log":
        x = x.abs() + 0.25
    if name == "log1p":
        x = x.abs() - 0.5
    if name == "logit":
        x[:6] = x.new_tensor([0.0, 0.125, 0.25, 0.75, 0.875, 1.0])
    if name == "digamma":
        x = x.abs() + 0.375
        x[:6] = x.new_tensor([-0.25, -0.75, -1.25, 0.5, 1.0, 8.0])
    if name == "i0":
        x[:6] = x.new_tensor([0.0, -0.001, -3.75, 3.75, 6.0, -6.0])
    oracle = (
        getattr(F, name)
        if name.startswith("hard") or name == "threshold"
        else getattr(torch, name)
    )

    params = {
        "logit": (0.125,),
        "threshold": (0.25, -1.25),
        "hardtanh": (-1.0, 1.0),
    }.get(name, ())
    m = import_module("flag_gems.ops." + name + ("" if name == "acosh" else "_"))

    def forward(t):
        z = t.clone()
        if name == "acosh":
            return m._acosh_inplace_autograd_func(z, out0=z)
        return getattr(m, name + "_")(z, *params)

    def reference(t):
        y = oracle(t, *params)
        return (y, t) if name == "acosh" else y

    def backward(xs, ys, dy):
        t = ys[1] if name == "acosh" else xs[0]
        g = dy[0]
        if generated:
            return m.inplace_vjp(g, t, *params)
        if name in ("atanh", "arctanh"):
            from flag_gems.ops.atanh import _atanh_backward

            return _atanh_backward(t, g)
        if name == "asinh":
            from flag_gems.ops.asinh import _asinh_backward

            return _asinh_backward(t, g)
        if name == "acosh":
            return m.acosh_backward_(g, t)
        if name == "threshold":
            return fg.threshold_backward(g, t, params[0])
        if name == "floor":
            from flag_gems.ops.floor import FloorFunction

            return FloorFunction.backward(None, g)
        if name == "sgn":
            from flag_gems.ops.sgn import sgn_backward

            return sgn_backward(t, g, ys[0])
        if name == "i0":
            from flag_gems.ops.i0 import i0_backward

            return i0_backward(g, t)
        if name == "digamma":
            from flag_gems.ops.digamma_backward import digamma_backward

            return digamma_backward(g, t)
        return getattr(fg, name + "_backward")(g, t, *params)

    return Case(
        dict(x=x),
        ("x",),
        forward,
        reference,
        backward,
        registered_ops=("zeros_like",) if name == "floor" else (),
    )
