"""Packed Qwen projections from main/influence/kernels/{qjvp,attn_jvp}.py."""

import torch
import torch.nn.functional as F

from common import Case, fp64, output


def make_case(root, op, generated):
    from main.influence.kernels import attn_jvp, qjvp

    if generated:
        from main.influence.kernels import vtc_jvp

    lengths = (70, 33)
    n = sum(lengths)
    pos = torch.cat([torch.arange(k, device="cuda", dtype=torch.int32) for k in lengths])
    # Give the two directions a common coordinate system at the kernel boundary.
    # No hidden conversion kernel is needed on either side.
    scale = torch.randint(-2, 3, (n,), device="cuda").float().exp2()
    eps = 1e-6
    if op == "qgdn-pre":
        groups, qk, hd, slots_per_pack = 80, 32, 128, 192
        c = groups * hd
        slots = pos.long()
        slots[lengths[0] :] += 128
        w = torch.randn(4, c, device="cuda") * 0.25
        b = torch.randn(c, device="cuda") * 0.1
        x, dx = torch.randn(2, n, c, device="cuda")
        args = (x, dx, scale, pos, w, b, slots)
        y = torch.zeros(groups, slots_per_pack, hd, device="cuda")
        dy = torch.zeros_like(y)
        y[:, slots] = dy[:, slots] = float("nan")
        if generated:

            def launch():
                return vtc_jvp.gdn_pre(x, dx, scale, pos, w, b, y, dy, slots, qk, eps, hd**-0.5)
        else:
            kernel = qjvp.kernels()["gdn_pre"]

            def launch():
                return kernel[n, c // 1024](
                    x,
                    scale,
                    dx,
                    scale,
                    pos,
                    w,
                    b,
                    y,
                    dy,
                    slots,
                    c,
                    qk,
                    eps,
                    slots_per_pack,
                    hd**-0.5,
                    HAS_T=True,
                    GB=8,
                    num_warps=4,
                )

        weight, bias = fp64(w, b)

        def primal(v):
            # Apply each sequence separately so a filter never crosses the pack boundary.
            parts = []
            for chunk in v.split(lengths):
                taps = F.pad(chunk, (0, 0, 3, 0)).unfold(0, 4, 1)
                parts.append(F.silu((taps * weight.T).sum(-1) + bias))
            a = torch.cat(parts).view(n, groups, hd)
            active = a[:, :qk]
            norm = active * torch.rsqrt(active.square().sum(-1, keepdim=True) + eps)
            values = torch.cat((norm[:, : qk // 2] * hd**-0.5, norm[:, qk // 2 :], a[:, qk:]), 1)
            return v.new_zeros(y.shape).index_copy(1, slots.cpu(), values.transpose(0, 1))

    elif op == "qrope":
        heads, hd, half = 16, 128, 32
        w = 1 + torch.randn(hd, device="cuda") * 0.1
        angles = torch.randn(max(lengths), half, device="cuda")
        cos, sin = angles.cos(), angles.sin()
        x, dx = torch.randn(2, n, heads * 2 * hd, device="cuda")
        args = (x, dx, scale, pos, w, cos, sin)
        y, dy = output(n, heads, hd), output(n, heads, hd)
        if generated:

            def launch():
                return vtc_jvp.attn_pre(x, dx, scale, w, cos, sin, pos, y, dy, eps)
        else:
            kernel = attn_jvp.kernels()["pre"]

            def launch():
                return kernel[n, heads // 8](
                    x,
                    scale,
                    dx,
                    scale,
                    w,
                    cos,
                    sin,
                    pos,
                    y,
                    dy,
                    2 * hd,
                    eps,
                    half,
                    H=heads,
                    HD=hd,
                    HB=8,
                    HAS_T=True,
                    num_warps=4,
                )

        weight, cosine, sine = fp64(w, cos[pos.long(), None], sin[pos.long(), None])

        def primal(v):
            q = v.view(n, heads, 2 * hd)[..., :hd]
            norm = F.rms_norm(q, (hd,), weight, eps)
            a, b, rest = norm.split((half, half, hd - 2 * half), -1)
            return torch.cat((a * cosine - b * sine, b * cosine + a * sine, rest), -1)
    else:
        raise ValueError(op)

    v, dv, s = fp64(x, dx, scale)
    ref, dref = torch.func.jvp(primal, (v * s[:, None],), (dv * s[:, None],))
    return Case(args, launch, {"y": y, "dy": dy}, {"y": ref, "dy": dref})
