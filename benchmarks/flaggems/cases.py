"""FlagGems launch pairs. Keep CUDA and library imports in the checkout worker."""

from dataclasses import dataclass
from typing import Callable


@dataclass
class Case:
    inputs: dict
    active: tuple[str, ...]
    forward: Callable
    reference: Callable
    backward: Callable
    # Some forwards also produce auxiliary tensors without cotangents.
    differentiable: tuple[int, ...] = (0,)
    handwritten_launches: int = 1
    generated_launches: int = 1
    phase = "backward"


@dataclass
class JointJVP:
    inputs: dict
    forward: Callable
    reference: Callable
    phase = "forward_jvp"


PACKED = ("swiglu", "geglu", "reglu")
FUSED = ("gelu_mul", "gelu_tanh_mul", "silu_mul", "silu_mul_clamp")
UNARY = (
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
OPS = (
    *PACKED,
    *UNARY,
    "threshold",
    "gelu",
    "gelu_tanh",
    *FUSED,
    "prelu",
    "glu",
    "glu_jvp",
    "glu_backward_jvp",
)


def autograd_case(inputs, active, forward, oracle, **kwargs):
    """Run the library's own autograd node using its original saved state."""
    import torch

    indices = [tuple(inputs).index(name) for name in active]

    def primal(*args):
        for i in indices:
            args[i].requires_grad_()
        return forward(*args)

    def backward(xs, ys, dy):
        return torch.autograd.grad(ys, [xs[i] for i in indices], dy, retain_graph=True)

    return Case(inputs, active, primal, oracle, backward, **kwargs)


def make_case(op, config, dtype, generated):
    import flag_gems as fg
    import torch
    import torch.nn.functional as F

    rows, cols = (67, 73) if config == "tail" else (512, 1024)

    def rand(*shape):
        return torch.randn(shape, dtype=torch.float32).to(dtype)

    if op in UNARY:
        x = rand(rows, cols)
        if op.startswith("log"):
            x = x.abs() + 0.125
        else:
            # Include ties and both saturated branches of the hard activations.
            x[0, :7] = torch.tensor([-4, -3, -1, 0, 1, 3, 4], dtype=dtype)
        forward = getattr(fg, op)
        oracle = getattr(F if op.startswith("hard") else torch, op)
        backward = getattr(fg, op + "_backward")
        extra = (-1.0, 1.0) if op == "hardtanh" else ()
        return Case(
            {"x": x},
            ("x",),
            forward,
            oracle,
            lambda xs, ys, dy: backward(dy[0], xs[0], *extra),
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
