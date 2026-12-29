"""Single-lane region kernels, including the optional primal stores."""

import torch
import torch.nn.functional as F
import triton

from common import Case, attention_reference, fp64, output


def make_case(root, op, generated):
    from backbones.transformer.ops.triton import region_jvp as kernels

    if generated:
        from backbones.transformer.ops.triton import region_vtc as ad

    b, h, length, hd = 2, 4, 193, 64
    dtype = torch.bfloat16

    def rand(*shape):
        return torch.randn(*shape, device="cuda", dtype=dtype)

    if op == "region-norm":
        width, eps = 1024, 1e-6
        x, dx = rand(2, b, length, width)
        w = rand(width)
        y, dy = output(*x.shape, dtype=dtype), output(*x.shape, dtype=dtype)
        inputs = x, dx, w

        def launch():
            if generated:
                return ad.rmsnorm(x, dx, w, y, dy, eps)
            return kernels._rmsnorm_jvp_row[(b * length,)](
                x,
                dx,
                w,
                y,
                dy,
                b * length,
                eps,
                D=width,
                R=1,
                EMIT_Y=True,
                num_warps=8,
            )

        (weight,) = fp64(w)
        ref, dref = torch.func.jvp(lambda z: F.rms_norm(z, (width,), weight, eps), fp64(x), fp64(dx))
    elif op == "region-qkv":
        # One launch for K, with nonzero channel offset, RoPE and a partial final tile.
        d3, offset, kw = 4 * h * hd, 2 * h * hd, 4
        x, dx = rand(2, b, length, d3)
        w = torch.randn(d3, kw, device="cuda") * 0.25
        bias = torch.randn(d3, device="cuda") * 0.1
        phase = torch.randn(length, hd // 2, device="cuda")
        cos, sin = phase.cos(), phase.sin()
        inputs = x, dx, w, bias, cos, sin
        shape = b, h, length, hd
        y, dy = output(*shape, dtype=dtype), output(*shape, dtype=dtype)

        def launch():
            if generated:
                return ad.prep(x, dx, w, bias, cos, sin, y, dy, offset)
            return kernels._fused_qkv_prep[triton.cdiv(length, 64), b * h](
                x,
                dx,
                x,
                x,
                x,
                w,
                bias,
                cos,
                sin,
                y,
                dy,
                b,
                length,
                d3,
                offset,
                x.numel(),
                y.numel(),
                H=h,
                HD=hd,
                KW=kw,
                R=1,
                SYNTH=False,
                ROPE=True,
                BL=64,
                HASBIAS=True,
                EMIT_PRIMAL=True,
                num_warps=4,
            )

        channels = slice(offset, offset + h * hd)
        weight, shift, cosine, sine = fp64(w[channels], bias[channels], cos, sin)

        def primal(z):
            rows = F.pad(z[..., channels], (0, 0, kw - 1, 0)).unfold(1, kw, 1)
            keys = ((rows * weight).sum(-1) + shift).view(b, length, h, hd)
            left, right = keys.transpose(1, 2).chunk(2, -1)
            return torch.cat((left * cosine - right * sine, left * sine + right * cosine), -1)

        ref, dref = torch.func.jvp(primal, fp64(x), fp64(dx))
    elif op == "region-attn":
        scale = hd**-0.5
        q, k, v, dq, dk, dv = rand(6, b, h, length, hd)
        inputs = q, k, v, dq, dk, dv
        y, dy = output(*q.shape, dtype=dtype), output(*q.shape, dtype=dtype)

        def launch():
            if generated:
                return ad.attention(*inputs, y, dy, scale)
            return kernels._flash_attention_jvp[triton.cdiv(length, 64), b * h](
                *inputs,
                y,
                dy,
                length,
                length,
                0,
                q.numel(),
                SCALE=scale,
                BM=64,
                BN=64,
                HD=hd,
                R=1,
                num_warps=4,
                num_stages=2,
            )

        mask = torch.ones(length, length, dtype=torch.bool).tril()
        ref, dref, _, _ = attention_reference(*inputs, scale, mask)
    else:
        raise ValueError(op)

    return Case(inputs, launch, {"y": y, "dy": dy}, {"y": ref, "dy": dref})
