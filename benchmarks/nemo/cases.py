"""NeMo training cases. All random tensors and FP64 oracles originate on CPU."""

from collections.abc import Callable
from dataclasses import dataclass

# The first configuration is the default for each operator.
CONFIGS = {
    "rnnt-logprobs": ("fp32", "bf16", "fp16", "fp64"),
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

    if op == "rnnt-logprobs":
        from nemo.collections.asr.parts.turbo_transducer.rnnt_logprobs_triton import (
            rnnt_logprobs_triton,
        )

        batch, time, steps, vocab = 3, 11, 8, 1025
        blank = 0
        tensors = {
            "logits": torch.randn(batch, time, steps, vocab).to(dtype),
            "targets": torch.randint(1, vocab, (batch, steps - 1)),
            "src": torch.tensor([time, 6, 1]),
            "tgt": torch.tensor([steps - 1, 4, 0]),
        }

        def forward(logits, targets, src, tgt):
            return rnnt_logprobs_triton(logits, targets, blank, src, tgt)

        def reference(logits, targets, src, tgt):
            p = logits.log_softmax(-1)
            indices = torch.nn.functional.pad(targets, (0, 1))[:, None, :, None]
            target = p.gather(-1, indices.expand(-1, time, -1, -1)).squeeze(-1)
            source = torch.arange(time)[None, :, None] < src[:, None, None]
            position = torch.arange(steps)
            return (
                target * (source & (position < tgt[:, None, None])),
                p[..., blank] * (source & (position <= tgt[:, None, None])),
            )

        return Case(
            tensors,
            ("logits",),
            ("target", "blank"),
            forward,
            reference,
            {"blank": blank},
            "_rnnt_logprobs_fwd_kernel",
            ("_rnnt_logprobs_bwd_kernel",),
            precision,
        )

    raise ValueError(op)
