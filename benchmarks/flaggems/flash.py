"""Attention in BSHD layout and its authentic handwritten launch variants."""

if __package__:
    from .contracts import Case
else:
    from contracts import Case

OPS = (
    "flash_split",
    "flash_split_gqa",
    "flash_split_causal",
    "flash_split_stage",
    "flash_packed",
    "flash_packed_gqa",
    "flash_packed_causal",
    "flash_packed_separate",
    "flash_dense",
    "flash_causal",
    "flash_wide",
    "flash_gqa",
    "flash_separate",
)


def _partial(config, rand, generated):
    import torch
    import triton
    from flag_gems.ops import flash_api as api
    from flag_gems.ops.flash_attention_backward import flash_attention_backward

    m, n = (33, 77) if config == "tail" else (128, 128)
    d = 32
    inputs = dict(
        q=rand(1, m, 1, d) * 0.25, k=rand(1, n, 1, d) * 0.25, v=rand(1, n, 1, d) * 0.25
    )
    scale = d ** (-0.5)

    def reference(q, k, v):
        logits = q.transpose(1, 2) @ k.transpose(1, 2).transpose(2, 3) * scale
        return (logits.softmax(-1) @ v.transpose(1, 2)).transpose(
            1, 2
        ), logits.logsumexp(-1)

    def forward(q, k, v):
        y = torch.empty_like(q)
        lse = torch.empty((1, 1, m), device=q.device, dtype=torch.float32)
        params = api.fwd_params(
            q,
            k,
            v,
            y,
            None,
            lse,
            q.stride(1),
            k.stride(1),
            v.stride(1),
            q.stride(2),
            k.stride(2),
            v.stride(2),
            y.stride(1),
            y.stride(2),
            q.stride(0),
            k.stride(0),
            v.stride(0),
            y.stride(0),
            False,
            None,
            False,
            None,
            False,
            None,
            1,
            0,
            1,
            1,
            1,
            m,
            n,
            triton.cdiv(m, 128) * 128,
            triton.cdiv(n, 32) * 32,
            d,
            d,
            False,
            0.0,
            scale,
            scale * 1.4426950408889634,
            False,
            1.0,
            1.0,
            255,
            None,
            False,
            False,
            False,
            -1,
            -1,
            False,
            False,
            False,
            None,
            0,
            0,
            None,
            0,
            0,
            0,
        )
        grid = (triton.cdiv(m, api.block_m_splitkv_heuristic(d)), 1, 1)
        api.flash_fwd_splitkv_kernel[grid](
            *params.args(),
            blocks_per_split=triton.cdiv(n, api.block_n_splitkv_heuristic(d)),
        )
        return y, lse

    def backward(xs, ys, dy):
        if generated:
            return api.mha_split_vjp(
                *xs, dy[0].transpose(1, 2)[None], softmax_scale=scale
            )
        return flash_attention_backward(
            dy[0], *xs, *ys, None, None, m, n, 0.0, False, None, None, scale=scale
        )

    return Case(inputs, tuple(inputs), forward, reference, backward)


def _packed(op, config, rand, generated):
    import torch
    from flag_gems.ops import flash_api as api
    from flag_gems.ops.flash_attention_backward import (
        flash_attention_backward,
        flash_attn_backward,
    )

    causal = op == "flash_packed_causal"
    grouped = op == "flash_packed_gqa"
    separate = causal or op == "flash_packed_separate"
    qs, ks = ((33, 11), (37, 16)) if config == "tail" else ((128, 64), (128, 96))
    if causal:
        ks = qs
    h = 1 if grouped else 2
    d = 32
    scale = d ** (-0.5)
    inputs = dict(
        q=rand(sum(qs), 2, d) * 0.25,
        k=rand(sum(ks), h, d) * 0.25,
        v=rand(sum(ks), h, d) * 0.25,
        cq=torch.tensor([0, qs[0], sum(qs)], dtype=torch.int32),
        ck=torch.tensor([0, ks[0], sum(ks)], dtype=torch.int32),
    )

    def packed(y, lse):
        return y, lse.t().contiguous() if separate else lse

    def reference(q, k, v, cq, ck):
        values = []
        logits = []
        for a, b, c in zip(q.split(qs), k.split(ks), v.split(ks)):
            scores = (
                a.transpose(0, 1)
                @ b.repeat_interleave(2 // h, dim=1).permute(1, 2, 0)
                * scale
            )
            if causal:
                scores = scores.masked_fill(
                    torch.ones_like(scores, dtype=torch.bool).triu(1), -float("inf")
                )
            logits.append(scores.logsumexp(-1))
            values.append(
                (
                    scores.softmax(-1)
                    @ c.repeat_interleave(2 // h, dim=1).transpose(0, 1)
                ).transpose(0, 1)
            )
        return packed(torch.cat(values), torch.cat(logits, dim=1))

    def forward(q, k, v, cq, ck):
        if generated:
            y, _, _, _, lse, *_ = api.mha_varlan_fwd(
                q,
                k,
                v,
                None,
                cq,
                ck,
                None,
                None,
                None,
                None,
                max(qs),
                max(ks),
                0.0,
                scale,
                False,
                causal,
                -1,
                -1,
                0.0,
                False,
                None,
            )
            return packed(y, lse)
        # Triton removed make_block_ptr. Compute the required saved values
        # with frozen dense kernels before timing the packed backward.
        ys, logs = [], []
        for a, b, c in zip(q.split(qs), k.split(ks), v.split(ks)):
            y, _, _, _, lse, *_ = api.mha_fwd(
                a[None],
                b[None],
                c[None],
                None,
                None,
                0.0,
                scale,
                causal,
                -1,
                -1,
                0.0,
                False,
                disable_splitkv=True,
            )
            ys.append(y[0])
            logs.append(lse[0])
        return packed(torch.cat(ys), torch.cat(logs, dim=1))

    def backward(xs, ys, dy):
        q, k, v, cq, ck = xs
        if generated:
            return api.mha_varlen_vjp(
                q,
                k,
                v,
                dy[0],
                cq,
                ck,
                max(qs),
                max(ks),
                is_causal=causal,
                softmax_scale=scale,
            )
        if separate:
            return flash_attn_backward(
                dy[0],
                q,
                k,
                v,
                *ys,
                cq,
                ck,
                max(qs),
                max(ks),
                is_causal=causal,
                softmax_scale=scale,
            )[:3]
        return flash_attention_backward(
            dy[0],
            q,
            k,
            v,
            *ys,
            cq,
            ck,
            max(qs),
            max(ks),
            0.0,
            causal,
            None,
            None,
            scale=scale,
        )

    return Case(
        inputs,
        ("q", "k", "v"),
        forward,
        reference,
        backward,
        handwritten_launches=2 if separate or grouped else 1,
    )


def make(op, config, rand, generated):
    import torch
    from flag_gems.ops import flash_api as api
    from flag_gems.ops.flash_attention_backward import (
        flash_attention_backward,
        flash_attn_backward,
    )

    if op == "flash_split_stage":
        return _partial(config, rand, generated)
    if op.startswith("flash_packed"):
        return _packed(op, config, rand, generated)
    split = op.startswith("flash_split")
    causal = op in ("flash_causal", "flash_split_causal")
    grouped = op in ("flash_gqa", "flash_split_gqa")
    separate = op == "flash_separate"
    d = 64 if op == "flash_wide" else 32
    m, n = (33, 37) if config == "tail" else (128, 128)
    if split:
        n = 197 if config == "tail" else 256
        if causal:
            m = n
    elif causal:
        n = m
    h = 1 if grouped else 2
    scale = d ** (-0.5)
    inputs = dict(
        q=rand(1, m, 2, d) * 0.25, k=rand(1, n, h, d) * 0.25, v=rand(1, n, h, d) * 0.25
    )

    def reference(q, k, v):
        if grouped:
            k, v = (a.repeat_interleave(2, dim=2) for a in (k, v))
        scores = (q.transpose(1, 2) @ k.transpose(1, 2).transpose(2, 3)) * scale
        if causal:
            scores = scores.masked_fill(
                torch.ones(m, n, dtype=torch.bool).triu(1 + n - m), -float("inf")
            )
        return (scores.softmax(-1) @ v.transpose(1, 2)).transpose(
            1, 2
        ), scores.logsumexp(-1)

    def forward(q, k, v):
        out, _, _, _, lse, *_ = api.mha_fwd(
            q,
            k,
            v,
            None,
            None,
            0.0,
            scale,
            causal,
            -1,
            -1,
            0.0,
            False,
            disable_splitkv=not split,
        )
        return out, lse

    def backward(xs, ys, dy):
        if generated and split:
            return api.mha_vjp(
                *xs, dy[0], disable_splitkv=False, is_causal=causal, softmax_scale=scale
            )
        if generated:
            return api.mha_vjp(*xs, dy[0], is_causal=causal, softmax_scale=scale)
        if separate:
            return flash_attn_backward(
                dy[0], *xs, *ys, is_causal=causal, softmax_scale=scale
            )[:3]
        return flash_attention_backward(
            dy[0], *xs, *ys, None, None, m, n, 0.0, causal, None, None, scale=scale
        )

    return Case(
        inputs,
        tuple(inputs),
        forward,
        reference,
        backward,
        handwritten_launches=2 if grouped or separate else 1,
        generated_launches=2 if split else 1,
        replay_launches=int(split),
    )
