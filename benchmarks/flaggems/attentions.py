"""Scaled dot-product attention. Check the library against CPU FP64 math."""

if __package__:
    from .contracts import autograd_case
else:
    from contracts import autograd_case

OPS = ("sdpa", "sdpa_causal", "sdpa_gqa", "sdpa_wide", "sdpa_24")


def make(op, config, rand, generated):
    import flag_gems as fg
    import torch

    causal = op == "sdpa_causal"
    grouped = op == "sdpa_gqa"
    m, n = (33, 37) if config == "tail" else (128, 128)
    if causal:
        n = m
    d = 48 if op == "sdpa_wide" else 24 if op == "sdpa_24" else 32
    kv_heads = 1 if grouped else 2
    inputs = dict(
        q=rand(1, 2, m, d) * 0.25,
        k=rand(1, kv_heads, n, d) * 0.25,
        v=rand(1, kv_heads, n, d) * 0.25,
    )

    def forward(q, k, v):
        return fg.scaled_dot_product_attention(
            q, k, v, is_causal=causal, enable_gqa=grouped
        )

    def reference(q, k, v):
        if grouped:
            k, v = (x.repeat_interleave(2, dim=1) for x in (k, v))
        scores = (q @ k.transpose(-1, -2)) * (d**-0.5)
        if causal:
            scores = scores.masked_fill(
                torch.ones(m, n, dtype=torch.bool).triu(1), -float("inf")
            )
        return scores.softmax(-1) @ v

    return autograd_case(
        inputs,
        tuple(inputs),
        forward,
        reference,
        handwritten_launches=2,
        kernel_scope=False,
    )
