"""Liger training calls and independent CPU FP64 oracles.

Keep imports lazy so the inventory works on a CPU without either checkout.
"""

from dataclasses import dataclass
from typing import Callable

# Keys are stable command-line names. Values name the upstream public autograd
# function, so the coverage check can catch additions to liger_kernel.ops.
OPS = {
    "relu_squared": "LigerReLUSquaredFunction",
    "swiglu": "LigerSiLUMulFunction",
    "swiglu_packed": "LigerFusedGateUpSiLUMulFunction",
    "geglu": "LigerGELUMulFunction",
    "softmax": "LigerSoftmaxFunction",
    "layer_norm": "LigerLayerNormFunction",
    "rms_norm": "LigerRMSNormFunction",
    "fused_add_rms_norm": "LigerFusedAddRMSNormFunction",
    "poly_norm": "LigerPolyNormFunction",
    "group_norm": "LigerGroupNormFunction",
    "modulated_rms_norm": "LigerModulatedRMSNormFunction",
    "embedding": "LigerEmbeddingFunction",
    "sparsemax": "LigerSparsemaxFunction",
    "dyt": "LigerDyTFunction",
    "rope": "LigerRopeFunction",
    "rope_strided": "LigerStridedRopeFunction",
    "qwen2vl_mrope": "LigerQwen2VLMRopeFunction",
    "llama4_rope": "LigerLlama4RopeFunction",
    "kl_div": "LigerKLDivLossFunction",
    "jsd": "LigerJSDFunction",
    "tvd": "LigerTVDLossFunction",
    "fused_ce_tvd": "LigerFusedCETVDFunction",
    "cross_entropy": "LigerCrossEntropyFunction",
    "attn_res": "LigerAttnResFunction",
    "mhc_pre": "LigerMHCPreFunction",
    "mhc_post_res": "LigerMHCPostResFunction",
    "neighborhood_attention": "LigerFusedNeighborhoodAttentionFunction",
    "multi_token_attention": "LigerMultiTokenAttentionFunction",
    "fused_linear_kl_div": "LigerFusedLinearKLDivFunction",
    "fused_linear_cross_entropy": "LigerFusedLinearCrossEntropyFunction",
    "fused_linear_jsd": "LigerFusedLinearJSDFunction",
    "grpo": "GrpoLossFunction",
    "fused_linear_score_centering": "LigerFusedLinearScoreCenteringFunction",
    "vocab_parallel_cross_entropy": "LigerVocabParallelCEFunction",
    "mhc_coeffs": "LigerMHCCoeffsFunction",
    "fused_moe": "LigerFusedMoEFunction",
    "mlp": "LigerMLPFunction",
}


# These are public functions in the frozen snapshot. List every exclusion
# explicitly, including wrapper classes which have no single Triton primal.
EXCLUDED = {
    "LigerFusedLinearScaledCrossEntropyFunction": "CuTe DSL, cuTile or PyTorch fallback",
    "LigerFusedLinearScaledCrossEntropyTPFunction": "native tensor-parallel CuTe or PyTorch fallback",
    "LigerTiledMLPFunction": "generic checkpointing of a supplied PyTorch module",
}

# A kernel ratio is only meaningful with a single target launch in both
# implementations. A composite still gets a GPU step measurement.
COMPOSITES = {"neighborhood_attention", "multi_token_attention", "mhc_coeffs", "fused_moe", "mlp"}

# These wrappers branch on a device scalar or build a dynamic token list.
# Measure actual launches in eager mode on both sides, without modifying the
# reference to allow graph capture.
HOST_SYNC = {
    "cross_entropy",
    "kl_div",
    "jsd",
    "tvd",
    "fused_linear_cross_entropy",
    "fused_linear_jsd",
    "fused_linear_kl_div",
    "fused_linear_score_centering",
    "fused_moe",
}


def inventory(source):
    """Audit the registry without importing Liger, Triton, or CUDA."""
    import ast

    parsed = ast.parse(source.read_text())
    public = {
        x.asname or x.name
        for node in parsed.body
        if isinstance(node, ast.ImportFrom)
        for x in node.names
        if (x.asname or x.name).endswith("Function")
    }
    paired = set(OPS.values())
    registered = paired | EXCLUDED.keys()
    if public != registered:
        raise ValueError(f"Unclassified {sorted(public - registered)}, stale {sorted(registered - public)}")
    if len(paired) != len(OPS) or paired.intersection(EXCLUDED):
        raise ValueError("An operator was counted twice")
    return len(public)


@dataclass
class Case:
    tensors: dict
    active: tuple[str, ...]
    forward: Callable
    oracle: Callable
    # Kernels which produce the gradient in forward need a different timing boundary.
    phase: str = "backward"
    launches: int = 1
    edge_check: Callable | None = None


def make_case(name, dtype, small):
    import liger_kernel.ops as ops
    import torch
    import torch.nn.functional as F

    apply = getattr(ops, OPS[name]).apply
    rows, width = (17, 257) if small else (2048, 4096)

    def rand(*shape):
        return torch.randn(*shape, dtype=torch.float32).to(dtype)

    if name == "relu_squared":
        return Case({"x": rand(rows, width)}, ("x",), apply, lambda x: x.relu().square())
    if name in ("geglu", "swiglu"):

        def gated(a, b):
            act = F.gelu(a, approximate="tanh") if name == "geglu" else F.silu(a)
            return act * b

        return Case({"gate": rand(rows, width), "up": rand(rows, width)}, ("gate", "up"), apply, gated)
    if name == "swiglu_packed":

        def packed(x):
            gate, up = x.chunk(2, -1)
            return F.silu(gate) * up

        return Case({"packed": rand(rows, 2 * width)}, ("packed",), apply, packed)
    if name == "softmax":
        return Case({"x": rand(rows, width)}, ("x",), apply, lambda x: x.softmax(-1))
    if name == "layer_norm":
        eps = 1e-5
        return Case(
            {"x": rand(rows, width), "weight": rand(width), "bias": rand(width)},
            ("x", "weight", "bias"),
            lambda x, w, b: apply(x, w, b, eps),
            lambda x, w, b: F.layer_norm(x, (width,), w, b, eps),
        )
    if name == "rms_norm":
        eps = 1e-6
        return Case(
            {"x": rand(rows, width), "weight": rand(width)},
            ("x", "weight"),
            lambda x, w: apply(x, w, eps, 0.0, "llama", False, None),
            lambda x, w: F.rms_norm(x, (width,), w, eps),
        )
    if name == "fused_add_rms_norm":
        eps = 1e-6
        return Case(
            {"x": rand(rows, width), "residual": rand(rows, width), "weight": rand(width)},
            ("x", "residual", "weight"),
            lambda x, r, w: apply(x, r, w, eps, 0.0, "llama", False),
            lambda x, r, w: (F.rms_norm(x + r, (width,), w, eps), x + r),
        )
    if name == "poly_norm":
        eps = 1e-6

        def polynomial(x, w, b):
            return sum(c * F.rms_norm(x.pow(i), (width,), eps=eps) for i, c in zip((3, 2, 1), w)) + b

        return Case(
            {"x": rand(rows, width), "weight": rand(3), "bias": rand(())},
            ("x", "weight", "bias"),
            lambda x, w, b: apply(x, w, b, eps, False),
            polynomial,
        )
    if name == "group_norm":
        batch, channels, groups, spatial = (3, 15, 5, 307) if small else (32, 128, 32, 2048)
        eps = 1e-5
        return Case(
            {"x": rand(batch, channels, spatial), "weight": rand(channels), "bias": rand(channels)},
            ("x", "weight", "bias"),
            lambda x, w, b: apply(x, w, b, channels, groups, eps),
            lambda x, w, b: F.group_norm(x, groups, w, b, eps),
        )
    if name == "modulated_rms_norm":
        eps = 1e-6
        batch, length = (3, 7) if small else (8, 256)
        return Case(
            {
                "x": rand(batch, length, width),
                "weight": rand(width),
                "scale": rand(batch, 1, width),
                "shift": rand(batch, 1, width),
            },
            ("x", "weight", "scale", "shift"),
            lambda x, w, s, b: apply(x, w, s, b, eps, 0.0, "llama", False),
            lambda x, w, s, b: F.rms_norm(x, (width,), w, eps) * (1 + s) + b,
        )
    if name == "embedding":
        vocab, tokens, dim = (41, 151, 133) if small else (8192, 4096, 1024)
        # Exercise both repeated and unused rows, including repeats across tiles.
        ids = torch.randint(vocab - 1, (tokens,))
        ids[-1] = ids[0]
        return Case(
            {"weight": rand(vocab, dim), "ids": ids},
            ("weight",),
            apply,
            lambda w, i: F.embedding(i, w),
        )
    if name == "sparsemax":

        def threshold(x):
            ordered = x.sort(dim=-1, descending=True).values
            rank = torch.arange(1, width + 1, dtype=x.dtype)
            prefix = ordered.cumsum(-1) - 1
            k = (ordered * rank > prefix).sum(-1, keepdim=True)
            return prefix.gather(-1, k - 1) / k

        def projection(x):
            return (x - threshold(x)).relu()

        # A BF16 row can land exactly on a face of the simplex. A unique
        # Jacobian does not exist there. Draw replacements before consulting
        # either GPU implementation and check the boundary rows separately.
        x = rand(rows, width)
        fixed = torch.full((2, width), -1.0, dtype=dtype)
        fixed[0, :4] = torch.tensor([0.5, 0.25, 0.25, 0.0])
        fixed[1, :7] = torch.tensor([0.375, 0.25, 0.125, 0.09375, 0.09375, 0.0625, 0.0])
        boundaries = [fixed]
        idx = torch.arange(rows)
        while idx.numel():
            candidate = x[idx].double()
            idx = idx[(candidate == threshold(candidate)).any(dim=-1)]
            if idx.numel():
                boundaries.append(x[idx])
                x[idx] = rand(len(idx), width)
        ties = torch.cat(boundaries)

        def check_boundary(check):
            # The positive support is mandatory. Exactly tied coordinates
            # may belong to either adjacent face, chosen here by the
            # rounded forward output. Never consult the returned gradient.
            z = ties.double()
            tau = threshold(z)
            source = ties.cuda().requires_grad_()
            y = apply(source, -1)
            selected = (z > tau) | ((z == tau) & (y.detach().cpu() > 0))
            g = torch.randn(z.shape, generator=torch.Generator().manual_seed(321)).to(dtype)
            (dx,) = torch.autograd.grad(y, source, g.cuda())
            mean = (g.double() * selected).sum(-1, keepdim=True) / selected.sum(-1, keepdim=True)
            ref = {"y": (z - tau).relu(), "dx": (g.double() - mean) * selected}
            return {"rows": len(z), "errors": check({"y": y, "dx": dx}, ref, dtype)}

        return Case({"x": x}, ("x",), lambda x: apply(x, -1), projection, edge_check=check_boundary)
    if name == "dyt":
        return Case(
            {
                "x": rand(rows, width),
                "alpha": torch.tensor([0.5], dtype=dtype),
                "gamma": rand(width),
                "beta": rand(width),
            },
            ("x", "alpha", "gamma", "beta"),
            apply,
            lambda x, alpha, gamma, beta: (alpha * x).tanh() * gamma + beta,
        )
    if name in ("rope", "rope_strided", "qwen2vl_mrope", "llama4_rope"):
        batch, seq, qh, kh, dim = (2, 13, 5, 2, 32) if small else (2, 2048, 16, 4, 128)
        if name == "llama4_rope":

            def complex_rotate(q, k, freqs):
                def rotate(x):
                    pairs = torch.view_as_complex(x.unflatten(-1, (-1, 2)))
                    return torch.view_as_real(pairs * freqs.to(torch.complex128)[None, :, None, :]).flatten(
                        -2
                    )

                return rotate(q), rotate(k)

            angle = torch.randn(seq, dim // 2)
            return Case(
                {
                    "q": rand(batch, seq, qh, dim),
                    "k": rand(batch, seq, kh, dim),
                    "freqs": torch.polar(torch.ones_like(angle), angle),
                },
                ("q", "k"),
                apply,
                complex_rotate,
            )

        def rotate(x, c, s):
            size = c.shape[-1]
            left, right, tail = x.split((size, size, dim - size * 2), -1)
            return torch.cat((c * left - s * right, c * right + s * left, tail), -1)

        if name == "rope_strided":
            rd = 3 * dim // 4

            def strided(qk, c, s):
                q, k = qk.split((qh, kh), dim=2)
                return apply(q, k, c, s, rd, 0)

            def partial(qk, c, s):
                return tuple(rotate(x, c[:, None, None], s[:, None, None]) for x in qk.split((qh, kh), 2))

            angle = torch.randn(seq, rd // 2)
            return Case(
                {"qk": rand(seq, batch, qh + kh, dim), "cos": angle.cos(), "sin": angle.sin()},
                ("qk",),
                strided,
                partial,
            )

        qk = {"q": rand(batch, qh, seq, dim), "k": rand(batch, kh, seq, dim)}
        sections = (dim // 8, 3 * dim // 16, 3 * dim // 16)
        if name == "qwen2vl_mrope":
            angle = torch.randn(3, batch, seq, dim // 2)
        else:
            angle = torch.randn(1, seq, dim // 2)

        def half(table):
            first = table[..., : dim // 2]
            if name == "qwen2vl_mrope":
                first = torch.cat([chunk[i] for i, chunk in enumerate(first.split(sections, -1))], -1)
            return first.unsqueeze(1)

        def split_rotate(q, k, c, s):
            return rotate(q, half(c), half(s)), rotate(k, half(c), half(s))

        table = torch.cat((angle, angle), dim=-1)
        return Case(
            dict(**qk, cos=table.cos(), sin=table.sin()),
            ("q", "k"),
            (lambda q, k, c, s: apply(q, k, c, s, sections)) if name == "qwen2vl_mrope" else apply,
            split_rotate,
        )
    if name in ("kl_div", "jsd", "tvd"):
        tokens, vocab = (17, 271) if small else (512, 16384)

        def logits():
            return torch.randn(tokens, vocab).log_softmax(-1).to(dtype)

        if name == "kl_div":
            return Case(
                {"student": logits(), "teacher": logits()},
                ("student",),
                lambda x, y: apply(x, y, "batchmean", True),
                lambda x, y: F.kl_div(x, y, reduction="batchmean", log_target=True),
            )
        labels = torch.arange(tokens) % vocab
        labels[::11] = -100
        if name == "jsd":
            import math

            def jsd(x, y, ids):
                mixture = torch.logaddexp(x, y) - math.log(2)
                divergence = x.exp() * (x - mixture) + y.exp() * (y - mixture)
                return 0.5 * divergence.sum(-1)[ids != -100].mean()

            return Case(
                {"student": logits(), "teacher": logits(), "labels": labels},
                ("student",),
                lambda x, y, ids: apply(x, y, ids, 0.5, -100, "nvidia-triton", None),
                jsd,
                phase="forward",
            )

        student = torch.randn(tokens, vocab).softmax(-1).to(dtype)
        teacher = torch.randn(tokens, vocab).softmax(-1).to(dtype)
        teacher[1] = student[1]
        return Case(
            {"student": student, "teacher": teacher, "labels": labels},
            ("student",),
            lambda x, y, ids: apply(x, y, ids, "batchmean", -100),
            lambda x, y, ids: 0.5 * (x - y).abs().sum(-1)[ids != -100].mean(),
            phase="forward",
        )
    if name == "fused_ce_tvd":
        tokens, vocab = (13, 521) if small else (512, 16384)
        targets = torch.randint(vocab, (tokens,))
        targets[::13] = -100

        def losses(student, teacher, labels):
            ce = F.cross_entropy(student, labels, reduction="none")
            tvd = 0.5 * (student.softmax(-1) - teacher.softmax(-1)).abs().sum(-1)
            return ce, tvd.masked_fill(labels == -100, 0.0)

        return Case(
            {"student": rand(tokens, vocab), "teacher": rand(tokens, vocab), "labels": targets},
            ("student",),
            apply,
            losses,
        )
    if name == "cross_entropy":
        tokens, vocab = (19, 521) if small else (512, 32000)
        target = torch.randint(vocab, (tokens,))
        target[::13] = -100
        return Case(
            {"logits": rand(tokens, vocab), "labels": target},
            ("logits",),
            lambda x, y: apply(x, y, None)[0],
            lambda x, y: F.cross_entropy(x, y),
            phase="forward",
        )
    if name == "attn_res":
        depth, tokens, width = (3, 17, 123) if small else (4, 1024, 2048)
        eps = 1e-6

        def residual(blocks, query, weight):
            scores = (F.rms_norm(blocks, (width,), weight, eps) * query).sum(-1)
            return (blocks * scores.softmax(0).unsqueeze(-1)).sum(0)

        return Case(
            {
                "blocks": rand(depth, tokens, width),
                "query": rand(width) * 0.02,
                "weight": torch.ones(width, dtype=dtype),
            },
            ("blocks", "query", "weight"),
            lambda x, q, w: apply(x, q, w, eps),
            residual,
        )
    if name in ("mhc_pre", "mhc_post_res"):
        tokens, streams, width = (35, 4, 141) if small else (1024, 4, 2048)
        x = rand(tokens, streams, width)
        weights = torch.rand(tokens, streams)
        if name == "mhc_pre":
            return Case(
                {"x": x, "pre": weights},
                ("x", "pre"),
                apply,
                lambda x, h: (x * h.unsqueeze(-1)).sum(-2),
            )
        return Case(
            {
                "x": x,
                "branch": rand(tokens, width),
                "post": weights,
                "res": torch.rand(tokens, streams, streams),
            },
            ("x", "branch", "post", "res"),
            apply,
            lambda x, f, h, r: r @ x + h.unsqueeze(-1) * f.unsqueeze(-2),
        )
    if name == "neighborhood_attention":
        batch, heads, length, dim = (1, 2, 29, 32) if small else (2, 8, 256, 64)
        window, dilation = 7, 2

        def neighborhood(q, k, v):
            positions = torch.arange(length)
            delta = positions[:, None] - positions[None, :]
            mask = (delta.abs() <= (window // 2) * dilation) & (delta % dilation == 0)
            scores = q @ k.transpose(-1, -2) / dim**0.5
            return scores.masked_fill(~mask, float("-inf")).softmax(-1) @ v

        return Case(
            {k: rand(batch, heads, length, dim) for k in ("q", "k", "v")},
            ("q", "k", "v"),
            lambda q, k, v: apply(q, k, v, window, dilation),
            neighborhood,
            launches=3,
        )

    if name == "multi_token_attention":
        batch, heads, length = (1, 2, 17) if small else (2, 4, 256)

        def causal(scores, weight, bias):
            mask = torch.ones(length, length, dtype=torch.bool).tril()
            probs = scores.masked_fill(~mask, float("-inf")).softmax(-1)
            return F.conv2d(F.pad(probs, (1, 1, 2, 0)), weight, bias).tril()

        return Case(
            {
                "scores": rand(batch, heads, length, length),
                "weight": rand(heads, heads, 3, 3),
                "bias": rand(heads),
            },
            ("scores", "weight", "bias"),
            lambda scores, w, b: apply(scores, w, b, 1, 1, 1, 1, False),
            causal,
            launches=3,
        )
    if name in ("fused_linear_cross_entropy", "fused_linear_kl_div", "fused_linear_jsd"):
        # Use one chunk per call on every device so both arms have a single
        # loss kernel. Matrix multiplies belong to the full training step.
        tokens, hidden, vocab = (17, 128, 111) if small else (512, 2048, 2048)
        if name == "fused_linear_kl_div":
            vocab = 521 if small else 8192
        x, w = rand(tokens, hidden), rand(vocab, hidden) / hidden**0.5
        active = ("x", "weight")
        data = {"x": x, "weight": w}
        labels = torch.randint(vocab, (tokens,))
        labels[::11] = -100
        if name == "fused_linear_cross_entropy":
            return Case(
                dict(**data, labels=labels),
                active,
                lambda x, w, ids: apply(x, w, ids)[0],
                lambda x, w, ids: F.cross_entropy(x @ w.T, ids),
                phase="forward",
            )
        if name == "fused_linear_kl_div":

            def kl(x, w, p, ids):
                log_q = (x @ w.T).log_softmax(-1)
                return (p * (p.clamp_min(1e-10).log() - log_q)).sum(-1)[ids != -100].mean()

            return Case(
                dict(**data, teacher=torch.randn(tokens, vocab).softmax(-1), labels=labels),
                active,
                apply,
                kl,
                phase="forward",
            )

        def projected_jsd(x, w, t, tw, ids):
            q, p = (x @ w.T).log_softmax(-1), (t @ tw.T).log_softmax(-1)
            log_m = ((q.exp() + p.exp()) * 0.5).log()
            div = q.exp() * (q - log_m) + p.exp() * (p - log_m)
            return 0.5 * div.sum(-1)[ids != -100].mean()

        return Case(
            dict(
                **data,
                teacher=rand(tokens, hidden),
                teacher_weight=rand(vocab, hidden) / hidden**0.5,
                labels=labels,
            ),
            active,
            apply,
            projected_jsd,
            phase="forward",
        )
    if name == "grpo":
        batch, length, vocab = (2, 7, 137) if small else (4, 128, 16384)
        logits = rand(batch, length + 1, vocab)
        ids = torch.randint(vocab, (batch, length))
        mask = torch.rand(batch, length) > 0.15
        advantage = torch.linspace(-1.0, 1.0, batch)
        logp = logits[:, :-1].float().log_softmax(-1).gather(-1, ids[..., None]).squeeze(-1)
        # Sample both clipped and unclipped ratios away from the boundary.
        old = logp + torch.tensor([-0.4, 0.1, 0.45])[ids % 3]
        ref = logp + torch.randn_like(logp) * 0.25

        def policy(x, old, ref, ids, adv, mask):
            logp = x[:, :-1].log_softmax(-1).gather(-1, ids[..., None]).squeeze(-1)
            ratio = (logp - old).exp()
            reward = torch.minimum(ratio * adv[:, None], ratio.clamp(0.8, 1.2) * adv[:, None])
            delta = ref - logp
            loss = -reward + 0.04 * (delta.expm1() - delta)
            return ((loss * mask).sum(-1) / mask.sum(-1).clamp_min(1)).mean()

        return Case(
            dict(logits=logits, old=old, ref=ref, ids=ids, advantage=advantage, mask=mask),
            ("logits",),
            lambda *a: apply(*a, 1.0, 0.04, 0.2, 0.2, False)[0],
            policy,
        )

    if name == "fused_linear_score_centering":
        batch, length, hidden, vocab = (3, 13, 41, 157) if small else (4, 128, 512, 4096)
        x, w = rand(batch, length, hidden), rand(vocab, hidden) / hidden**0.5
        proposal = x.float() @ w.float().T
        proposal = (proposal + torch.randn_like(proposal) * 0.5).log_softmax(-1)
        top, head = proposal.topk(16, dim=-1)
        sampled = torch.multinomial(proposal.exp().flatten(0, 1), 1).view(batch, length)
        sampled[:, ::4] = head[:, ::4, 0]
        token = proposal.gather(-1, sampled[..., None]).squeeze(-1)
        mask = torch.rand(batch, length) > 0.1
        advantage = torch.linspace(-0.5, 1.5, batch)

        def score(x, w, ids, mask, adv, token, head, top):
            logp = (x @ w.T).log_softmax(-1)
            sampled = logp.gather(-1, ids[..., None]).squeeze(-1)
            selected = logp.gather(-1, head)
            q_head = top.exp()
            p_head = selected.detach().exp()
            rho = (1 - q_head.sum(-1)).clamp_min(0) / (1 - p_head.sum(-1)).clamp_min(1e-6)
            residual = q_head - rho[..., None] * p_head
            entropy = -(logp.exp() * logp).sum(-1).detach()
            value = sampled - (residual * selected).sum(-1) + rho * entropy
            return -(adv[:, None] * value)[mask].mean()

        return Case(
            dict(x=x, weight=w, ids=sampled, mask=mask, advantage=advantage, token=token, head=head, top=top),
            ("x", "weight"),
            lambda *a: apply(*a)[0],
            score,
            phase="forward",
        )
    if name == "vocab_parallel_cross_entropy":
        length, batch, vocab = (11, 3, 533) if small else (256, 2, 32000)
        target = torch.randint(vocab, (length, batch))
        target[::7, 0] = -100
        smoothing = 0.1 if small else 0.0

        def local_ce(x, y):
            loss = F.cross_entropy(x.flatten(0, 1), y.flatten(), label_smoothing=smoothing, reduction="none")
            return loss.view_as(y)

        return Case(
            {"logits": rand(length, batch, vocab), "target": target},
            ("logits",),
            lambda x, y: apply(x, y, None, -100, smoothing, "pytorch", "global"),
            local_ce,
        )

    if name == "mhc_coeffs":
        n, streams, width, iterations = (19, 4, 37, 4) if small else (1024, 4, 256, 8)
        k, columns = streams * width, 2 * streams + streams**2
        rms_eps, pre_eps, sink_eps = 1e-6, 1e-4, 1e-6

        def mixing(x, phi, bias, pre, post, res):
            norm = F.rms_norm(x.flatten(1), (k,), eps=rms_eps)
            a, b, c = (norm @ phi).split((streams, streams, streams**2), dim=-1)
            h_pre = (a * pre + bias[:streams]).sigmoid() + pre_eps
            h_post = (b * post + bias[streams : 2 * streams]).sigmoid() * 2.0
            logits = (c * res + bias[2 * streams :]).view(n, streams, streams)
            matrix = logits.softmax(-1) + sink_eps
            for i in range(iterations):
                if i:
                    matrix = matrix / (matrix.sum(-1, keepdim=True) + sink_eps)
                matrix = matrix / (matrix.sum(-2, keepdim=True) + sink_eps)
            return h_pre, h_post, matrix

        args = dict(
            x=rand(n, streams, width),
            phi=rand(k, columns) / k**0.5,
            bias=torch.randn(columns) * 0.1,
            pre=torch.tensor(1.0),
            post=torch.tensor(0.75),
            res=torch.tensor(0.5),
        )
        return Case(
            args,
            tuple(args),
            lambda *a: apply(*a, True, iterations, rms_eps, pre_eps, sink_eps, 2.0),
            mixing,
            launches=2,
        )
    if name == "mlp":
        # TMA requires 16-byte aligned row strides. Exercise masked tails
        # and non-unit multipliers in the small configuration.
        batch, length, width, hidden = (2, 37, 96, 264) if small else (2, 256, 256, 512)
        gate_scale, down_scale = (1.7, 0.85) if small else (1.0, 1.0)

        def mlp(x, gate, up, down):
            projected = F.silu(F.linear(x, gate) * gate_scale) * F.linear(x, up)
            return F.linear(projected, down) * down_scale

        return Case(
            dict(
                x=rand(batch, length, width),
                gate=rand(hidden, width) / width**0.5,
                up=rand(hidden, width) / width**0.5,
                down=rand(width, hidden) / hidden**0.5,
            ),
            ("x", "gate", "up", "down"),
            lambda *a: apply(*a, gate_scale, down_scale),
            mlp,
        )
    if name == "fused_moe":
        tokens, experts, hidden, intermediate, k = (31, 4, 65, 49, 2) if small else (512, 8, 256, 128, 2)
        scores, ids = torch.randn(tokens, experts).topk(k, -1)
        weights = scores.softmax(-1).to(dtype)

        def experts_forward(x, first, second, ids, weights):
            # Evaluate only assignments to each expert, without constructing
            # a tokens x experts x weights tensor.
            out = torch.zeros_like(x)
            for e in range(experts):
                token, slot = torch.where(ids == e)
                gate, up = F.linear(x[token], first[e]).chunk(2, dim=-1)
                y = F.linear(F.silu(gate) * up, second[e])
                out = out.index_add(0, token, y * weights[token, slot, None])
            return out

        return Case(
            dict(
                x=rand(tokens, hidden),
                gate_up=rand(experts, 2 * intermediate, hidden) / hidden**0.5,
                down=rand(experts, hidden, intermediate) / intermediate**0.5,
                ids=ids.int(),
                weights=weights,
            ),
            ("x", "gate_up", "down", "weights"),
            apply,
            experts_forward,
            launches=3,
        )
    raise ValueError(name)
