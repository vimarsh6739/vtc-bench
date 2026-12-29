"""NeMo training cases. All random tensors and FP64 oracles originate on CPU."""

from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass, field

# The first configuration is the default for each operator.
CONFIGS = {
    "rnnt-logprobs": ("fp32", "bf16", "fp16", "fp64", "blank-only", "large-bf16", "large-fp32"),
    "rnnt-kl": ("symmetric", "asymmetric", "bf16", "fp16", "fp64", "large-bf16", "large-fp32"),
    "rnnt-loss": ("fp32", "time-short", "bf16", "fp16", "fp64"),
    "ctc": ("fp32", "bf16", "fp16", "large-bf16"),
    "depthwise": ("fp32", "asymmetric", "bf16", "fp16"),
    "subsampling": ("fp32", "causal", "tf32", "bf16", "fp16"),
    "packed-depthwise": ("fp32", "causal", "bf16", "fp16", "width32"),
    "rel-pos": ("fp32", "ragged", "bf16", "fp16"),
    "rnnt-joint": ("atomic", "chunked", "chunks", "packed", "bf16", "fp16", "production", "blank-only"),
    "rnnt-joint-kl": (
        "atomic",
        "asymmetric",
        "chunked",
        "chunks",
        "packed",
        "bf16",
        "fp16",
        "production",
        "blank-only",
    ),
}


# Independent diagnostic inputs with known FP64 mismatches in the frozen arm.
DIAGNOSTICS = {
    "rnnt-logprobs": ("collision",),
    "rnnt-loss": ("large-fp32",),
    "ctc": ("wide",),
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
    tuners: dict = field(default_factory=dict)
    dyadic_seeds: bool = False
    deterministic: bool = False
    reverse_count: Callable | None = None
    compare_kernel: bool = True
    settings: Callable = nullcontext


def configure_tuning(module, autotune):
    """Pin one upstream candidate unless a full search is requested."""
    from triton.runtime.autotuner import Autotuner

    kernels = {name: obj for name, obj in vars(module).items() if isinstance(obj, Autotuner)}
    if not autotune:
        for kernel in kernels.values():
            kernel.configs = kernel.configs[:1]
    return kernels


def make_case(op, config, autotune=False):
    import torch

    large = config.startswith("large-")
    config = config.removeprefix("large-")
    precision = config if config in ("fp16", "bf16", "fp64") else "fp32"
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32, "fp64": torch.float64}[
        precision
    ]

    vocab_shape = (3, 127, 33, 1025) if large else (3, 11, 8, 1025)
    if op == "rnnt-kl":
        from nemo.collections.asr.parts.turbo_transducer.rnnt_consistency_triton import (
            kl_loss_triton,
        )

        symmetric = config != "asymmetric"
        tensors = {
            "teacher": torch.randn(vocab_shape).to(dtype),
            "student": torch.randn(vocab_shape).to(dtype),
            "mask": torch.rand(vocab_shape[:-1]) > 0.25,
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

        batch, time, steps, vocab = vocab_shape
        if config == "blank-only":
            steps = 1
        blank = 0
        tensors = {
            "logits": torch.randn(batch, time, steps, vocab).to(dtype),
            "targets": torch.randint(1, vocab, (batch, steps - 1)),
            "src": torch.tensor([time, 110, 63] if large else [time, 6, 1]),
            "tgt": torch.tensor([32, 30, 16] if large else [steps - 1, min(steps - 1, 4), 0]),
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

        time, steps = (65, 66) if large or config == "fp64" else (13, 8)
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
        # Both grids include packed gaps, trailing slack and an empty transcript.
        if large:
            # The first transcript needs a 128-lane state vector.
            rows, vocab = 375, 257
            lengths = [129, 119, 71, 50]
            offsets = [0, 130, 250, 323, 373]
            targets = torch.randint(1, vocab, (4, 40))
            nlabels = [40, 0, 29, 17]
        else:
            rows, vocab = 30, 1027 if config == "wide" else 17
            lengths = [10, 7, 6, 2]
            offsets = [0, 11, 20, 26, 28]
            # The last utterance has repeated, unalignable labels.
            targets = torch.tensor([[1, 1, 2, 3], [0, 0, 0, 0], [3, 2, 1, 0], [2, 2, 0, 0]])
            nlabels = [4, 0, 3, 2]
        tensors = {
            "log_probs": torch.randn(rows, vocab).log_softmax(-1).to(dtype),
            "cu": torch.tensor(offsets, dtype=torch.int32),
            "lengths": torch.tensor(lengths),
            "targets": targets,
            "nlabels": torch.tensor(nlabels),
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

    if op == "depthwise":
        from nemo.collections.asr.parts.triton import depthwise_conv

        tuners = configure_tuning(depthwise_conv, autotune)
        batch, height, width, channels = 3, 23, 13, 67
        stride = (2, 1) if config == "asymmetric" else (2, 2)
        start = (1, 0) if config == "asymmetric" else (1, 1)
        end = (1, 2) if config == "asymmetric" else (1, 1)
        lengths = torch.tensor([height, 12, 0])
        tensors = {
            "features": torch.randn(batch, height, width, channels).to(dtype),
            "weight": torch.randn(channels, 1, 3, 3).to(dtype),
            "bias": torch.randn(channels).to(dtype),
            "lengths": lengths,
            "out_lengths": (lengths + 1) // 2,
        }

        def forward(features, weight, bias, lengths, out_lengths):
            return depthwise_conv.dw_conv2d(features, weight, bias, stride, start, end, lengths, out_lengths)

        def reference(features, weight, bias, lengths, out_lengths):
            mask = torch.arange(height)[None, :, None, None] < lengths[:, None, None, None]
            x = (features * mask).permute(0, 3, 1, 2)
            x = torch.nn.functional.pad(x, (start[1], end[1], start[0], end[0]))
            y = torch.nn.functional.conv2d(x, weight, bias, stride=stride, groups=channels)
            valid = torch.arange(y.shape[2])[None, None, :, None] < out_lengths[:, None, None, None]
            return (y * valid).permute(0, 2, 3, 1)

        return Case(
            tensors,
            ("features", "weight", "bias"),
            ("out",),
            forward,
            reference,
            {"stride": stride, "pad_start": start, "pad_end": end},
            "_forward_kernel",
            ("_input_grad_kernel", "_weight_grad_kernel"),
            precision,
            tuners,
        )

    if op == "subsampling":
        from nemo.collections.asr.parts.triton import subsampling

        tuners = configure_tuning(subsampling, autotune)
        batch, time, freq, channels = 3, 23, 17, 67
        pad = 2 if config == "causal" else 1
        exact = config in ("fp32", "causal")

        def values(*shape):
            if exact:
                # Exactly representable TF32 products, including ReLU ties.
                return torch.randint(-4, 5, shape).float() / 8
            return torch.randn(shape).to(dtype)

        tensors = {
            "mel": values(batch, 1, time, freq),
            "conv_weight": values(channels, 1, 3, 3),
            "conv_bias": values(channels),
            "depth_weight": values(channels, 1, 3, 3),
            "depth_bias": values(channels),
            "lengths": torch.tensor([time, 12, 1]),
        }

        def forward(mel, conv_weight, conv_bias, depth_weight, depth_bias, lengths):
            out, _ = subsampling.fused_conv_relu_dw(
                mel, conv_weight, conv_bias, depth_weight, depth_bias, pad, 1, lengths
            )
            return out

        def mask(x, lengths):
            return x * (torch.arange(x.shape[2])[None, None, :, None] < lengths[:, None, None, None])

        def reference(mel, conv_weight, conv_bias, depth_weight, depth_bias, lengths):
            padding = (pad, 1, pad, 1)
            x = torch.nn.functional.pad(mask(mel, lengths), padding)
            mid = torch.nn.functional.conv2d(x, conv_weight, conv_bias, stride=2).relu()
            lengths = (lengths + pad) // 2
            x = torch.nn.functional.pad(mask(mid, lengths), padding)
            out = torch.nn.functional.conv2d(x, depth_weight, depth_bias, stride=2, groups=channels)
            return mask(out, (lengths + pad) // 2).permute(0, 2, 3, 1)

        return Case(
            tensors,
            ("conv_weight", "conv_bias", "depth_weight", "depth_bias"),
            ("out",),
            forward,
            reference,
            {"pad_start": pad, "pad_end": 1, "dyadic": exact},
            "_forward_kernel",
            ("_backward_kernel",),
            "tf32" if config == "tf32" else precision,
            tuners,
            dyadic_seeds=exact,
        )

    if op == "packed-depthwise":
        from nemo.collections.asr.parts.triton.packed_depthwise_conv import (
            packed_depthwise_conv1d,
        )

        width, channels = (4, 16) if config == "causal" else (5, 44)
        if config == "width32":
            width, channels, dtype, precision = 32, 256, torch.bfloat16, "bf16"
        pad = width - 1 if config == "causal" else (width - 1) // 2
        has_bias = config != "causal"
        count = 174
        tensors = {
            "x": torch.randn(count, channels).to(dtype),
            "weight": (torch.randn(channels, width) * width**-0.5).to(dtype),
            "starts": torch.tensor([1, 58, 58, 97], dtype=torch.int32),
            "lengths": torch.tensor([56, 0, 35, 71], dtype=torch.int32),
        }
        active = ("x", "weight")
        if has_bias:
            tensors["bias"] = torch.randn(channels).to(dtype)
            active += ("bias",)

        def forward(x, weight, starts, lengths, bias=None):
            return packed_depthwise_conv1d(x, weight, bias, starts, lengths, pad_left=pad, check_bounds=False)

        def reference(x, weight, starts, lengths, bias=None):
            result = torch.zeros_like(x)
            for start, n in zip(starts.tolist(), lengths.tolist(), strict=True):
                if n:
                    padded = torch.nn.functional.pad(x[start : start + n].t()[None], (pad, width - 1 - pad))
                    conv = torch.nn.functional.conv1d(padded, weight[:, None], bias, groups=channels)
                    result[start : start + n] = conv[0].t()
            return result

        return Case(
            tensors,
            active,
            ("out",),
            forward,
            reference,
            {"pad_left": pad, "check_bounds": False, "bias": has_bias},
            "_window_kernel",
            ("_window_kernel", "_filter_grad_kernel"),
            precision,
            deterministic=True,
        )

    if op == "rel-pos":
        import triton
        from nemo.collections.asr.parts.triton import rel_pos_attention as attention

        n, d = (113, 44) if config == "ragged" else (13, 32)
        if config in ("bf16", "fp16"):
            n, d = 67, 64
        heads = 2
        scale = d**-0.5
        total = 2 * n + 2
        active = ("q", "k", "v", "pos_query", "pos_emb")
        tensors = {
            name: torch.randn(total if name != "pos_emb" else 2 * n - 1, heads, d).to(dtype)
            for name in active
        }
        tensors.update(
            starts=torch.tensor([0, n + 1, n + 1, 2 * n], dtype=torch.int32),
            lengths=torch.tensor([n, 0, n // 2, 1], dtype=torch.int32),
        )

        def forward(q, k, v, pos_query, pos_emb, starts, lengths):
            return attention.packed_rel_pos_attention(
                q, k, v, pos_query, pos_emb, starts, lengths, n, scale=scale, check_lengths=False
            )

        def reference(q, k, v, pos_query, pos_emb, starts, lengths):
            out = torch.zeros_like(q)
            for start, length in zip(starts.tolist(), lengths.tolist(), strict=True):
                if not length:
                    continue
                rows = slice(start, start + length)
                index = torch.arange(length)
                offsets = n - 1 + index[None, :] - index[:, None]
                content = torch.einsum("ihd,jhd->hij", q[rows], k[rows])
                position = torch.einsum("ihd,ijhd->hij", pos_query[rows], pos_emb[offsets])
                scores = ((content + position) * scale).softmax(-1)
                out[rows] = torch.einsum("hij,jhd->ihd", scores, v[rows])
            return out

        def reverse_count():
            # The generated reverse schedules query tiles in order.
            padded = attention._head_dim_block(d)
            key = ("reverse", torch.cuda.current_device(), dtype, padded)
            ladder = attention.BACKWARD_TILES if padded <= 64 else attention.BACKWARD_TILES_WIDE
            tile = ladder[attention._tiles_in_use[key]][0]
            return triton.cdiv(n, tile)

        return Case(
            tensors,
            active,
            ("out",),
            forward,
            reference,
            {"scale": scale, "max_seqlen": n, "dropout_p": 0.0, "check_lengths": False},
            "_forward_kernel",
            ("_delta_kernel", "_dkv_kernel", "_dq_kernel"),
            precision,
            deterministic=True,
            reverse_count=reverse_count,
        )

    if op in ("rnnt-joint", "rnnt-joint-kl"):
        from joint import make_joint

        return make_joint(config, dtype, precision, autotune, paired=op == "rnnt-joint-kl")

    raise ValueError(op)
