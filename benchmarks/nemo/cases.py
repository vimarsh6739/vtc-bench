"""NeMo training cases. All random tensors and FP64 oracles originate on CPU."""

from collections.abc import Callable
from dataclasses import dataclass

# The first configuration is the default for each operator.
CONFIGS = {
    "rnnt-logprobs": ("fp32", "bf16", "fp16", "fp64"),
    "rnnt-kl": ("symmetric", "asymmetric", "bf16", "fp16", "fp64"),
    "rnnt-loss": ("fp32", "time-short", "bf16", "fp16", "fp64"),
    "ctc": ("fp32", "bf16", "fp16"),
}


# Independent diagnostic inputs with known FP64 mismatches in the frozen arm.
DIAGNOSTICS = {"rnnt-logprobs": ("collision",), "ctc": ("wide",)}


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

        if config == "collision":
            tensors["targets"][0, 0] = blank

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

    if op == "rnnt-loss":
        from nemo.collections.asr.parts.turbo_transducer.rnnt_loss_triton import (
            rnnt_loss_from_logprobs_triton,
        )

        time, steps = (65, 66) if config == "fp64" else (13, 8)
        if config == "time-short":
            time, steps = steps, time
        # Generate two log probabilities at each state. The third transition
        # gives the labels less than unit total mass.
        scores = torch.randn(3, time, steps, 3).log_softmax(-1).to(dtype)
        tensors = {
            "target": scores[..., 0].contiguous(),
            "blank": scores[..., 1].contiguous(),
            "src": torch.tensor([time, time - 2, 1]),
            "tgt": torch.tensor([steps - 1, 3, 0]),
        }

        def forward(target, blank, src, tgt):
            return rnnt_loss_from_logprobs_triton(target, blank, src, tgt)

        def reference(target, blank, src, tgt):
            # Enumerate predecessor arcs in row-major order on CPU. Autograd
            # differentiates this independent scalar recurrence.
            losses = []
            for i, (nt, nu) in enumerate(zip(src.tolist(), tgt.tolist(), strict=True)):
                prev = []
                for t in range(nt):
                    row = []
                    for u in range(nu + 1):
                        if t:
                            skip = prev[u] + blank[i, t - 1, u]
                        if u:
                            emit = row[-1] + target[i, t, u - 1]
                        if t and u:
                            row.append(torch.logaddexp(skip, emit))
                        elif t:
                            row.append(skip)
                        elif u:
                            row.append(emit)
                        else:
                            row.append(target.new_zeros(()))
                    prev = row
                losses.append(-prev[-1] - blank[i, nt - 1, nu])
            return torch.stack(losses)

        return Case(
            tensors,
            ("target", "blank"),
            ("loss",),
            forward,
            reference,
            {"fastemit_lambda": 0.0},
            "_rnnt_fwd_kernel",
            ("_rnnt_bwd_kernel",),
            precision,
        )

    if op == "ctc":
        from nemo.collections.asr.parts.triton.ctc_loss import packed_ctc_loss

        blank = 0
        vocab = 1027 if config == "wide" else 17
        # Leave gaps and slack in the packed storage. The second utterance
        # has no targets and the last one has repeated, unalignable labels.
        lengths = [10, 7, 6, 2]
        offsets = [0, 11, 20, 26, 28]
        tensors = {
            "log_probs": torch.randn(30, vocab).log_softmax(-1).to(dtype),
            "cu": torch.tensor(offsets, dtype=torch.int32),
            "lengths": torch.tensor(lengths),
            "targets": torch.tensor([[1, 1, 2, 3], [0, 0, 0, 0], [3, 2, 1, 0], [2, 2, 0, 0]]),
            "nlabels": torch.tensor([4, 0, 3, 2]),
        }
        options = {"blank": blank, "zero_infinity": True, "bounded": True}

        def forward(log_probs, cu, lengths, targets, nlabels):
            return packed_ctc_loss(log_probs, cu, lengths, targets, nlabels, **options)

        def reference(log_probs, cu, lengths, targets, nlabels):
            # CPU CTC implements the same logit-gradient convention for
            # log probability inputs, including quantized distributions.
            seqs = [log_probs[i : i + n] for i, n in zip(cu.tolist()[:-1], lengths.tolist(), strict=True)]
            padded = torch.nn.utils.rnn.pad_sequence(seqs)
            return torch.nn.functional.ctc_loss(
                padded, targets, lengths, nlabels, blank=blank, reduction="none", zero_infinity=True
            )

        return Case(
            tensors,
            ("log_probs",),
            ("loss",),
            forward,
            reference,
            options,
            "_alpha_kernel",
            ("_beta_grad_kernel",),
            precision,
        )

    raise ValueError(op)
