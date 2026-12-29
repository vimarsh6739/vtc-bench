"""Activation primals, including operators with auxiliary outputs."""

if __package__:
    from .contracts import Case
else:
    from contracts import Case

OPS = ("softplus", "softshrink", "hardshrink", "log_sigmoid", "log_sigmoid_forward")


def make(op, config, rand, generated):
    import flag_gems as fg
    import torch

    rows, cols = (67, 73) if config == "tail" else (512, 1024)

    import torch.nn.functional as F

    x = rand(rows, cols)
    x[0, :3] = torch.tensor([0.0, 0.5, -0.5])
    if op == "softplus":
        from importlib import import_module

        mod = import_module("flag_gems.ops.softplus")
        fn = mod.softplus_primal_vjp if generated else mod.softplus_backward
        return Case(
            {"x": x},
            ("x",),
            lambda x: fg.softplus(x, 1.5, 5.0),
            lambda x: F.softplus(x, 1.5, 5.0),
            lambda xs, ys, dy: fn(dy[0], xs[0], 1.5, 5.0),
        )
    if op == "softshrink":
        return Case(
            {"x": x},
            ("x",),
            fg.softshrink,
            F.softshrink,
            lambda xs, ys, dy: fg.softshrink_backward(dy[0], xs[0]),
        )
    if op == "hardshrink":
        return Case(
            {"x": x},
            ("x",),
            fg.hardshrink,
            F.hardshrink,
            lambda xs, ys, dy: fg.hardshrink_backward(dy[0], xs[0]),
        )
    if op == "log_sigmoid":
        return Case(
            {"x": x},
            ("x",),
            fg.log_sigmoid,
            F.logsigmoid,
            lambda xs, ys, dy: fg.log_sigmoid_backward(
                dy[0], xs[0], xs[0].new_empty(0)
            ),
        )
    if op == "log_sigmoid_forward":
        from flag_gems.ops.log_sigmoid_forward import log_sigmoid_forward_backward

        return Case(
            {"x": x},
            ("x",),
            fg.log_sigmoid_forward,
            lambda x: (F.logsigmoid(x), torch.exp(-x.abs())),
            lambda xs, ys, dy: log_sigmoid_forward_backward(dy[0], xs[0], ys[1]),
        )
    raise KeyError(op)
