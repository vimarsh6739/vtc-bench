"""Luma TVM time-direction attention, including the normalization outputs."""

import torch
import triton

from common import Case, attention_reference, fp64, output


def make_case(root, op, generated):
    from jvp_utils.ryu_triton import _flash_attention_jvp_multihead_kernel as kernel

    if generated:
        from jvp_utils import ryu_vtc

    b, h, length, kv, d = 1, 4, 253, 253, 64
    scale, dtype = d**-0.5, torch.float16
    padded = triton.cdiv(length, 128) * 128
    q, k, v = torch.randn(3, b, h, length, d, dtype=dtype, device="cuda")
    dq, dk, dv = torch.randn(3, b, h, length, d, dtype=dtype, device="cuda") * 0.1
    inputs = q, k, v, dq, dk, dv
    y, dy = output(*q.shape, dtype=dtype), output(*q.shape, dtype=dtype)
    m, mu, li = (output(b, h, padded) for _ in range(3))

    def grid(meta):
        return b * h, triton.cdiv(length, meta["BLOCK_M"])

    def launch():
        if generated:
            return ryu_vtc.attention(*inputs, y, dy, m, mu, li, scale)
        return kernel[grid](
            *inputs,
            y,
            dy,
            m,
            mu,
            li,
            *q.stride(),
            *k.stride(),
            *v.stride(),
            *dq.stride(),
            *dk.stride(),
            *dv.stride(),
            *y.stride(),
            *dy.stride(),
            b,
            h,
            length,
            kv,
            padded,
            d,
            triton.next_power_of_2(d),
            scale,
        )

    ref, dref, lse, dlse = attention_reference(*inputs, scale)
    a, keys = fp64(q, k)
    scores = (a @ keys.transpose(-1, -2)) * scale
    divisor = (scores - scores.amax(-1, keepdim=True)).exp().sum(-1)
    # The public wrapper allocates the statistics rounded up to a multiple of 128.
    outputs = {"y": y, "dy": dy, "m": m[..., :length], "mu": mu[..., :length], "li": li[..., :length]}
    expected = {"y": ref, "dy": dref, "m": lse, "mu": dlse, "li": divisor}
    return Case(inputs, launch, outputs, expected)
