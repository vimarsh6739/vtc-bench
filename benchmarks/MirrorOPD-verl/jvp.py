"""MirrorOPD contiguous FP32 bank with K=1 and FP64 internal reductions."""

import torch
import torch.nn.functional as F
import triton

from common import Case, fp64, output


def make_case(root, op, generated):
    from examples.mirroropd.research.backends import _jvp_triton as kernels

    if generated:
        from examples.mirroropd.research.backends import _jvp_vtc as ad

    seq, eps = 257, 1e-6
    if op == "opd-swiglu":
        inter = 2816
        gu, dgu = torch.randn(2, seq, 2 * inter, device="cuda")
        y, dy = output(seq, inter), output(seq, inter)
        args = (gu, dgu)

        def launch():
            if generated:
                return ad.swiglu(gu, dgu, y, dy)
            return kernels._swiglu_jvp_kernel[seq, triton.cdiv(inter, 1024)](
                gu,
                dgu,
                y,
                dy,
                1,
                inter,
                BLOCK_I=1024,
                num_warps=8,
                enable_fp_fusion=False,
            )

        def primal(u):
            gate, up = u.chunk(2, -1)
            return F.silu(gate) * up

        ref, dref = torch.func.jvp(primal, fp64(gu), fp64(dgu))
    else:
        rope = op == "opd-rope"
        heads, dim = (16, 128) if rope else (1, 3584)
        shape = (seq, heads, dim) if rope else (seq, dim)
        x, dx = torch.randn(2, *shape, device="cuda")
        w, dw = torch.randn(2, dim, device="cuda")
        args = (x, dx, w, dw)
        if rope:
            angle = torch.randn(seq, dim // 2, device="cuda").repeat(1, 2)
            cos, sin = angle.cos(), angle.sin()
            args += (cos, sin)
            y, dy = output(heads, seq, dim), output(heads, seq, dim)
            cosine, sine = fp64(cos[:, None], sin[:, None])

            def launch():
                if generated:
                    return ad.rmsnorm_rope(x, dx, w, dw, cos, sin, y, dy, eps)
                return kernels._rmsnorm_rope_jvp_permute_kernel[seq, heads](
                    x,
                    dx,
                    w,
                    dw,
                    cos,
                    sin,
                    y,
                    dy,
                    seq,
                    heads,
                    1,
                    dim,
                    x.stride(0),
                    x.stride(1),
                    dx.stride(0),
                    heads * dim,
                    dx.stride(1),
                    cos.stride(0),
                    sin.stride(0),
                    eps,
                    DY_HSKD=True,
                    BLOCK_HALF=dim // 2,
                    num_warps=2,
                    enable_fp_fusion=False,
                )
        else:
            y, dy = output(seq, dim), output(seq, dim)

            def launch():
                if generated:
                    return ad.rmsnorm(x, dx, w, dw, y, dy, eps)
                return kernels._rmsnorm_jvp_kernel[(seq,)](
                    x,
                    dx,
                    w,
                    dw,
                    y,
                    dy,
                    1,
                    dim,
                    eps,
                    BLOCK_D=triton.next_power_of_2(dim),
                    num_warps=8,
                    enable_fp_fusion=False,
                )

        def primal(u, weight):
            z = F.rms_norm(u, (dim,), weight, eps)
            if not rope:
                return z
            left, right = z.chunk(2, -1)
            return (z * cosine + torch.cat((-right, left), -1) * sine).transpose(0, 1)

        ref, dref = torch.func.jvp(primal, fp64(x, w), fp64(dx, dw))

    return Case(args, launch, {"y": y, "dy": dy}, {"y": ref, "dy": dref})
