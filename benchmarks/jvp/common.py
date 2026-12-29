"""Shared interface for single-kernel forward-mode comparisons."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

# Relative L2 and Linf limits for each output, including auxiliary FP32 stores.
LIMITS = {
    torch.float32: (3e-6, 1e-5),
    torch.float16: (0.002, 0.005),
    torch.bfloat16: (0.008, 0.016),
}


@dataclass
class Case:
    inputs: tuple[torch.Tensor, ...]
    launch: Callable[[], Any]  # Returns the compiled kernel for this launch.
    outputs: dict[str, torch.Tensor]
    expected: dict[str, torch.Tensor]

    def check(self):
        if not self.outputs or self.outputs.keys() != self.expected.keys():
            raise ValueError("Missing or unexpected kernel outputs")
        errors = {}
        for key, result in self.outputs.items():
            ref = self.expected[key]
            if result.shape != ref.shape or ref.dtype != torch.float64:
                raise ValueError(f"Expected a matching FP64 reference for {key}")
            diff = result.cpu().double() - ref
            l2 = float(diff.norm() / ref.norm().clamp_min(1e-30))
            linf = float(diff.abs().max() / ref.abs().max().clamp_min(1e-30))
            max_l2, max_linf = LIMITS[result.dtype]
            if not (l2 <= max_l2 and linf <= max_linf):
                raise AssertionError(f"{key} failed FP64 check, relative L2={l2:.3g}, Linf={linf:.3g}")
            errors[key] = {"l2": l2, "linf": linf}
        return errors


def fp64(*tensors):
    return tuple(t.cpu().double() for t in tensors)


def output(*shape, dtype=torch.float32):
    return torch.full(shape, float("nan"), device="cuda", dtype=dtype)


def attention_reference(q, k, v, dq, dk, dv, scale, mask=None):
    """Dense CPU FP64 math for [batch, head, sequence, feature] attention."""

    def attention(a, b, c):
        scores = a @ b.transpose(-1, -2) * scale
        if mask is not None:
            scores = scores.masked_fill(~mask, -torch.inf)
        return scores.softmax(-1) @ c, scores.logsumexp(-1)

    (out, lse), (dout, dlse) = torch.func.jvp(attention, fp64(q, k, v), fp64(dq, dk, dv))
    return out, dout, lse, dlse
