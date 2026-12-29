"""Comparisons along the final and interior axes."""

if __package__:
    from .contracts import Case
else:
    from contracts import Case

OPS = (
    "softmax_inner",
    "softmax_non_inner",
    "log_softmax_inner",
    "log_softmax_non_inner",
)


def make(op, config, rand, generated):
    from importlib import import_module
    import torch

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
