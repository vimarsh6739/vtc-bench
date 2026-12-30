"""Kernel and joint-derivative case contracts, shared by all families."""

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
    replay_launches: int = 0
    kernel_scope: bool = True
    preprocess: tuple[str, ...] = ()
    reference_preprocess: tuple[str, ...] = ()
    postprocess: tuple[str, ...] = ()
    capture_graph: bool = True
    match_output_strides: bool = False
    cotangent_scale: float = 1.0
    # Some handwritten VJPs call ATen operators. Scope the library's CUDA
    # registration to these exact primitives in both workers.
    registered_ops: tuple[str, ...] = ()
    # A separate value oracle may be more accurate than the FP64
    # autograd forward. Keep both comparisons independent of the GPU.
    primal_reference: Callable | None = None
    # A one-input diagonal Jacobian maps the incoming cotangent by JVP.
    diagonal_jvp: bool = False
    phase = "backward"


@dataclass
class JointJVP:
    inputs: dict
    forward: Callable
    reference: Callable
    phase = "forward_jvp"


def autograd_case(inputs, active, forward, oracle, **kwargs):
    """Run the library's own autograd node using its original saved state."""
    import torch

    indices = [tuple(inputs).index(name) for name in active]

    def primal(*args):
        for i in indices:
            args[i].requires_grad_()
        return forward(*args)

    def backward(xs, ys, dy):
        outputs = tuple(ys[i] for i in kwargs.get("differentiable", (0,)))
        return torch.autograd.grad(
            outputs, [xs[i] for i in indices], dy, retain_graph=True
        )

    return Case(inputs, active, primal, oracle, backward, **kwargs)


@dataclass
class JointVJP:
    """One output and a seeded VJP, both materialized by the timed step."""

    inputs: dict
    active: tuple[str, ...]
    forward: Callable
    reference: Callable
    capture_graph: bool = True
    phase = "forward_backward"
