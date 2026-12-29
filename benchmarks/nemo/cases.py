"""NeMo training cases. All random tensors and FP64 oracles originate on CPU."""

from collections.abc import Callable
from dataclasses import dataclass

# The first configuration is the default for each operator.
CONFIGS = {
    "rnnt-kl": ("symmetric", "asymmetric", "bf16", "fp16", "fp64"),
}


@dataclass
class Case:
    tensors: dict
    active: tuple[str, ...]
    outputs: tuple[str, ...]
    forward: Callable
    reference: Callable
    parameters: dict
    primal: str
    backward: tuple[str, ...]
    # Precision of the work, including computations that return wider tensors.
    precision: str = "fp32"


def make_case(op, config):
    import torch

    precision = config if config in ("fp16", "bf16", "fp64") else "fp32"
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32, "fp64": torch.float64}[
        precision
    ]

    if op == "rnnt-kl":
        from nemo.collections.asr.parts.turbo_transducer.rnnt_consistency_triton import (
            kl_loss_triton,
        )

        symmetric = config != "asymmetric"
        shape = (3, 11, 8, 1025)
        tensors = {
            "teacher": torch.randn(shape).to(dtype),
            "student": torch.randn(shape).to(dtype),
            "mask": torch.rand(shape[:-1]) > 0.25,
        }
        active = ("teacher", "student") if symmetric else ("student",)

        def forward(teacher, student, mask):
            return kl_loss_triton(teacher, student, mask, symmetric)

        def reference(teacher, student, mask):
            p, q = teacher.log_softmax(-1), student.log_softmax(-1)
            pq = torch.nn.functional.kl_div(q, p.detach(), reduction="none", log_target=True)
            if symmetric:
                qp = torch.nn.functional.kl_div(p, q.detach(), reduction="none", log_target=True)
                pq = (pq + qp) / 2
            return pq.sum(-1) * mask

        return Case(
            tensors,
            active,
            ("kl",),
            forward,
            reference,
            {"symmetric": symmetric},
            "_kl_div_fwd_kernel",
            ("_kl_div_bwd_kernel",),
            precision,
        )

    raise ValueError(op)
