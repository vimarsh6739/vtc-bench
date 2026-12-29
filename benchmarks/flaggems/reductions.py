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
OPS = (
    *AXES,
    "sum",
    "mean",
    "softmax_inner",
    "softmax_non_inner",
    "log_softmax_inner",
    "log_softmax_non_inner",
)


def make(op, config, rand, generated):
    from importlib import import_module
    import torch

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
