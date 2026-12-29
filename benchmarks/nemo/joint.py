"""Joint projection and log probabilities, including a packed pruned lattice."""

from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch

from cases import Case


def make_joint(config, dtype, precision, autotune, *, paired=False):
    if paired:
        from nemo.collections.asr.parts.turbo_transducer import (
            rnnt_joint_fused_vocab_consistency_triton as module,
        )

        function = module.rnnt_joint_fused_vocab_consistency_triton
        prefix = "_rnnt_joint_fused_vocab_consistency"
    else:
        from nemo.collections.asr.parts.turbo_transducer import (
            rnnt_joint_fused_vocab_triton as module,
        )

        function = module.rnnt_joint_fused_vocab_triton
        prefix = "_rnnt_joint_fused_vocab"
    mode = "chunked" if config in ("chunked", "chunks", "bf16", "fp16", "production") else "atomic"
    packed = config == "packed"
    multiple = config == "chunks"
    symmetric = config != "asymmetric"
    batch, time, steps = 3, 31 if multiple else 11, 8
    if config == "blank-only":
        steps = 1
    width = 3 if packed else steps
    hidden, vocab = 40, 35
    if config == "production":
        hidden, vocab, dtype, precision = 640, 1025, torch.bfloat16, "bf16"
    blank = vocab - 1
    copies = 2 if paired else 1
    tensors = {
        "hidden": (torch.randn(copies * batch, time, width, hidden) * 0.5).to(dtype),
        "weight": torch.randn(vocab, hidden) * hidden**-0.5,
        "bias": torch.randn(vocab) * 0.3,
        "targets": torch.randint(0, blank, (batch, steps - 1)).repeat(copies, 1),
        "src": torch.tensor([time, 1, time - 3]).repeat(copies),
        "tgt": torch.tensor([steps - 1, 0, min(steps - 1, 3)]).repeat(copies),
    }
    if packed:
        tensors["starts"] = torch.randint(0, steps - width + 1, (batch, time), dtype=torch.int32)
        tensors["starts"][1, 0] = 0

    # In the multi-chunk case use the same minimum-row fixture as upstream.
    # Restore the module setting so the single-chunk measurements remain independent.
    buffer_bytes = 1 if multiple else module.CHUNKED_BWD_GRAD_LOGITS_BUFFER_BYTES
    options = {
        "blank_id": blank,
        "use_high_precision_mm": precision == "fp32",
        "backward_mode": mode,
    }
    if paired:
        options["consistency_symmetrical"] = symmetric

    def forward(hidden, weight, bias, targets, src, tgt, starts=None):
        return function(hidden, targets, tgt, src, weight, bias, pruning_range_starts=starts, **options)

    def reference(hidden, weight, bias, targets, src, tgt, starts=None):
        # Evaluate a dense log-softmax in FP64. Match the quantized BF16
        # projection operand while preserving the master parameter as a leaf.
        w = weight + (weight.bfloat16().double() - weight).detach() if dtype == torch.bfloat16 else weight
        p = torch.nn.functional.linear(hidden, w, bias).log_softmax(-1)
        position = torch.arange(width).expand(batch, time, -1)
        if packed:
            position = position + starts.long().unsqueeze(-1)
        position = position.repeat(copies, 1, 1)
        labels = (
            torch.nn.functional.pad(targets, (0, 1)).unsqueeze(1).expand(-1, time, -1).gather(-1, position)
        )
        source = torch.arange(time)[None, :, None] < src[:, None, None]
        valid = source & (position <= tgt[:, None, None])
        has_target = source & (position < tgt[:, None, None])
        target = p.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
        outputs = []
        for values, mask in ((target, has_target), (p[..., blank], valid)):
            if packed:
                full = values.new_full((copies * batch, time, steps), -torch.inf)
                values = full.scatter(-1, position, values.masked_fill(~mask, -torch.inf))
            else:
                values = values * mask
            outputs.append(values)
        if paired:
            teacher, student = p.chunk(2)
            kl = torch.nn.functional.kl_div(student, teacher.detach(), reduction="none", log_target=True)
            if symmetric:
                reverse = torch.nn.functional.kl_div(
                    teacher, student.detach(), reduction="none", log_target=True
                )
                kl = (kl + reverse) / 2
            outputs.append(kl.sum(-1) * valid[:batch])
        return tuple(outputs)

    count = 3 if multiple else 1
    backward = "_bwd_grad_logits_triton_kernel" if mode == "chunked" else "_bwd_triton_kernel"
    tuners = {name: getattr(module, name) for name in (prefix + "_fwd_triton_kernel", prefix + backward)}

    @contextmanager
    def settings():
        with ExitStack() as stack:
            stack.enter_context(patch.object(module, "CHUNKED_BWD_GRAD_LOGITS_BUFFER_BYTES", buffer_bytes))
            if not autotune:
                for name, tuner in tuners.items():
                    # Keep both arms on the same tile. The first needed 112 KiB on dev35.
                    second = (
                        name == "_rnnt_joint_fused_vocab_bwd_grad_logits_triton_kernel"
                        and precision == "fp32"
                    )
                    stack.enter_context(patch.object(tuner, "configs", [tuner.configs[int(second)]]))
            yield

    return Case(
        tensors,
        ("hidden", "weight", "bias"),
        ("target", "blank", "kl") if paired else ("target", "blank"),
        forward,
        reference,
        {**options, "packed": packed, "chunk_budget_bytes": buffer_bytes},
        prefix + "_fwd_triton_kernel",
        (prefix + backward,) * count,
        precision,
        tuners,
        reverse_count=lambda: count,
        compare_kernel=mode == "atomic",
        settings=settings,
    )
