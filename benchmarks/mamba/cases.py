"""Per-definition math and launch boundaries. Only workers import Mamba."""

import itertools
from collections.abc import Callable
from dataclasses import dataclass

# The first configuration is representative. Keep distinct kernels separate
# even when their Python function names coincide in different source files.
OPERATORS = {
    "swiglu": ("_swiglu_fwd_kernel", ("default", "tail")),
    "gated-norm": ("_layer_norm_fwd_1pass_kernel", ("default", "pre-gate", "no-gate")),
    "layer-norm": ("_layer_norm_fwd_1pass_kernel", ("default", "parallel", "rms")),
    "bmm": ("_bmm_chunk_fwd_kernel", ("default", "both")),
    "state-passing": ("_state_passing_fwd_kernel", ("default", "no-init")),
    "chunk-cumsum": ("_chunk_cumsum_fwd_kernel", ("default", "no-bias")),
    "chunk-state": ("_chunk_state_fwd_kernel", ("default", "tail")),
    "chunk-scan": ("_chunk_scan_fwd_kernel", ("default", "plain")),
    "angle-dt": ("angle_dt_fwd_kernel", ("default", "plain", "packed")),
    "segsum": ("dacs_segsum_kernel", ("default", "c16")),
    "segsum-varlen": ("dacs_segsum_kernel_varlen", ("default", "aligned")),
    "siso": ("mamba3_siso_fwd_kernel", ("default", "plain", "packed", "wide", "long")),
}
CONFIGS = {op: configs for op, (_, configs) in OPERATORS.items()}

# Isolated Mamba2 stages for a 2,048-token sequence and d_model=1,024.
# Expansion by two gives 32 heads of width 64. The state has width 128,
# one group and eight 256-token chunks. Keep the short SwiGLU tail and
# the Mamba3-only operators in the original shape sweeps.
MAMBA2_CONFIGS = {
    op: CONFIGS[op] for op in (
        "gated-norm", "layer-norm", "bmm", "state-passing", "chunk-cumsum", "chunk-state", "chunk-scan"
    )
}
MAMBA2_CONFIGS["swiglu"] = ("default",)


@dataclass
class Case:
    inputs: dict
    oracle: Callable
    forward: Callable
    handwritten: tuple[str, ...]
    # Raw stages return (outputs, saved) and receive inputs, outputs, saved, seeds.
    backward: Callable | None = None
    active: tuple[str, ...] | None = None
    # Some upstream VJPs include an immediate consumer of the raw outputs.
    consumer: Callable | None = None


def make_case(op, config, dtype, generated, *, large=False, mamba2=False):
    import torch
    from torch.nn import functional as F

    if mamba2:
        if config not in MAMBA2_CONFIGS.get(op, ()):
            raise ValueError(f"No Mamba2 shape for {op}/{config}")
        large = True

    def rand(*shape):
        return torch.randn(shape).to(dtype)

    if op == "swiglu":
        from mamba_ssm.ops.triton.k_activations import swiglu

        def oracle(xy):
            x, y = xy.chunk(2, -1)
            return F.silu(x) * y

        width = 2048 if mamba2 else (512 if config == "default" else 129)
        xy = rand(2048 if large else 257, 2 * width)
        return Case({"xy": xy}, oracle, lambda xy: swiglu(xy), ("_swiglu_bwd_kernel",))

    if op == "gated-norm":
        from mamba_ssm.ops.triton.layernorm_gated import layernorm_fn

        width = 2048 if mamba2 else 512
        before = config != "pre-gate"
        rms = config != "no-gate"
        group = 64 if rms and not mamba2 else width
        data = {"x": rand(2048 if large else 193, width), "weight": torch.randn(width)}
        if config != "pre-gate":
            data["bias"] = torch.randn(width)
        if config != "no-gate":
            data["z"] = rand(*data["x"].shape)

        def oracle(x, weight, bias=None, z=None):
            u = x if before else x * F.silu(z)
            u = u.reshape(-1, group)
            if not rms:
                u = u - u.mean(-1, keepdim=True)
            value = (u * (u.square().mean(-1, keepdim=True) + 1e-5).rsqrt()).reshape_as(x) * weight
            if bias is not None:
                value = value + bias
            return value * F.silu(z) if before and z is not None else value

        def forward(x, weight, bias=None, z=None):
            return layernorm_fn(x, weight, bias, z, 1e-5, group, before, rms)

        return Case(data, oracle, forward, ("_layer_norm_bwd_kernel",))

    if op == "layer-norm":
        from mamba_ssm.ops.triton.layer_norm import layer_norm_fn

        shape = (2048, 1024) if large else (131, 384)
        if mamba2:
            shape = (2048, 2048)
        data = {"x": rand(*shape), "weight": torch.randn(shape[-1])}
        parallel = config == "parallel"
        rms = config == "rms"
        if not rms:
            data["bias"] = torch.randn(shape[-1])
        if parallel:
            data.update(
                residual=rand(*shape),
                x1=rand(*shape),
                weight1=torch.randn(shape[-1]),
                bias1=torch.randn(shape[-1]),
            )

        def forward(x, weight, bias=None, **kw):
            return layer_norm_fn(x, weight, bias, **kw, eps=1e-5, prenorm=parallel, is_rms_norm=rms)

        def oracle(x, weight, bias=None, **kw):
            if parallel:
                x = x + kw["x1"] + kw["residual"]
            u = x if rms else x - x.mean(-1, keepdim=True)
            u = u * (u.square().mean(-1, keepdim=True) + 1e-5).rsqrt()
            out = u * weight if rms else u * weight + bias
            if parallel:
                return out, u * kw["weight1"] + kw["bias1"], x
            return out

        return Case(data, oracle, forward, ("_layer_norm_bwd_kernel",))

    if op == "bmm":
        from mamba_ssm.ops.triton import ssd_bmm

        chunk_size = 128 if large else 64
        shape = (2, 1024, 2, 64) if large else (2, 103, 2, 48)
        if mamba2:
            chunk_size, shape = 256, (2, 2048, 1, 128)
        count = (shape[1] + chunk_size - 1) // chunk_size
        data = {"a": rand(*shape), "b": rand(*shape)}
        both = config == "both"

        def oracle(a, b):
            def chunks(tensor):
                padded = F.pad(tensor, (0, 0, 0, 0, 0, count * chunk_size - shape[1]))
                return padded.reshape(2, count, chunk_size, *shape[2:]).transpose(2, 3)

            return chunks(a) @ chunks(b).transpose(-1, -2)

        def forward(a, b):
            return ssd_bmm._bmm_chunk_fwd(a, b, chunk_size), ()

        def backward(inputs, outputs, state, seeds):
            a, b = inputs["a"], inputs["b"]
            (g,) = seeds
            if both and generated:
                return ssd_bmm._bmm_chunk_vjp(a, b, g)
            db = ssd_bmm._bmm_chunk_bwd(a, g)
            if both:
                return ssd_bmm._bmm_chunk_bwd(b, g.transpose(-1, -2)), db
            return (db,)

        return Case(
            data,
            oracle,
            forward,
            ("_bmm_chunk_bwd_kernel",) * (2 if both else 1),
            backward,
            None if both else ("b",),
        )

    if op == "state-passing":
        from mamba_ssm.ops.triton.ssd_state_passing import state_passing

        count, heads, dim = (16, 8, 4096) if large else (7, 4, 257)
        if mamba2:
            count, heads, dim = 8, 32, 64 * 128
        data = {"states": rand(2, count, heads, dim), "dA_chunk_cumsum": -torch.rand(2, heads, count)}
        if config != "no-init":
            data["initial_states"] = rand(2, heads, dim)

        def oracle(states, dA_chunk_cumsum, initial_states=None):
            current = torch.zeros_like(states[:, 0]) if initial_states is None else initial_states
            history = []
            for chunk, decay in zip(states.unbind(1), dA_chunk_cumsum.unbind(-1), strict=True):
                history.append(current)
                current = current * decay.exp().unsqueeze(-1) + chunk
            return torch.stack(history, 1), current

        return Case(data, oracle, state_passing, ("_state_passing_bwd_kernel",))

    if op == "chunk-cumsum":
        from mamba_ssm.ops.triton import ssd_chunk_state as mod

        c, count, heads = (128, 8, 16) if large else (64, 2, 5)
        if mamba2:
            c, count, heads = 256, 8, 32
        softplus = config != "no-bias"
        limit = (0.125, 1.75)
        data = {"dt": rand(2, count * c - 25, heads), "A": -torch.rand(heads)}
        if softplus:
            data["dt_bias"] = torch.randn(heads)

        def oracle(dt, A, dt_bias=None):
            if dt_bias is not None:
                dt = dt + dt_bias
            if softplus:
                dt = F.softplus(dt)
            steps = F.pad(dt.clamp(*limit).transpose(1, 2), (0, 25)).reshape(2, heads, count, c)
            return (steps * A[None, :, None, None]).cumsum(-1), steps

        def forward(dt, A, dt_bias=None):
            return mod._chunk_cumsum_fwd(dt, A, c, dt_bias, softplus, limit), ()

        def backward(inputs, outputs, state, seeds):
            prefix, steps = seeds
            if generated:
                launch = mod._chunk_cumsum_vjp
            else:
                # SSD's handwritten kernel receives the increment cotangent.
                # The caller's reverse prefix pass belongs in full GPU time.
                prefix = prefix.flip(-1).cumsum(-1).flip(-1)
                launch = mod._chunk_cumsum_bwd
            grads = launch(prefix, steps, **inputs, dt_softplus=softplus, dt_limit=limit)
            return grads[: len(inputs)]

        return Case(data, oracle, forward, ("_chunk_cumsum_bwd_kernel",), backward)

    if op in ("chunk-state", "chunk-scan"):
        heads, groups = (32, 1) if mamba2 else (4, 2)
        if mamba2:
            count, c, n, p = 8, 256, 128, 64
        elif large:
            count, c, n, p = 8, 128, 64, 64
        else:
            count, c, n, p = 2, 64, 32, 48 if op == "chunk-state" else 32

    if op == "chunk-state":
        from mamba_ssm.ops.triton.ssd_chunk_state import chunk_state

        length = count * c - (0 if config == "default" else 25)
        steps = torch.rand(2, heads, count, c)
        data = {
            "B": rand(2, length, groups, n) * 0.2,
            "x": rand(2, length, heads, p),
            "dt": steps,
            "dA_cumsum": -(0.01 + steps * 0.1).cumsum(-1),
        }

        def oracle(B, x, dt, dA_cumsum):
            padded = count * c - length
            b = F.pad(B.repeat_interleave(heads // groups, dim=2), (0, 0, 0, 0, 0, padded))
            u = F.pad(x, (0, 0, 0, 0, 0, padded))
            factor = dt * (dA_cumsum[..., -1:] - dA_cumsum).exp()
            return torch.einsum(
                "bhct,bcthp,bcthn->bchpn", factor, u.reshape(2, count, c, heads, p), b.reshape(2, count, c, heads, n)
            )

        return Case(data, oracle, chunk_state, ("_chunk_state_bwd_dx_kernel", "_chunk_state_bwd_db_kernel"))

    if op == "chunk-scan":
        from mamba_ssm.ops.triton import ssd_chunk_scan as mod

        steps = torch.rand(1, heads, count, c)
        data = {
            "cb": rand(1, count, groups, c, c) * 0.2,
            "x": rand(1, count * c, heads, p),
            "dt": steps,
            "dA_cumsum": -(0.01 + 0.1 * steps).cumsum(-1),
            "C": rand(1, count * c, groups, n) * 0.2,
            "states": rand(1, count, heads, p, n) * 0.2,
        }
        gated = config == "default"
        if gated:
            data.update(D=torch.randn(heads, p), z=rand(1, count * c, heads, p))

        def oracle(cb, x, dt, dA_cumsum, C, states, D=None, z=None):
            a = dA_cumsum.transpose(1, 2)
            coeff = (a.unsqueeze(-1) - a.unsqueeze(-2)).exp().tril()
            weights = cb.repeat_interleave(heads // groups, dim=2) * coeff * dt.transpose(1, 2).unsqueeze(-2)
            local = torch.einsum("bchij,bcjhp->bcihp", weights, x.reshape(1, count, c, heads, p))
            query = C.repeat_interleave(heads // groups, dim=2).reshape(1, count, c, heads, n)
            history = torch.einsum("bchi,bcihn,bchpn->bcihp", a.exp(), query, states)
            out = (local + history).reshape_as(x)
            return out if z is None else (out + x * D) * F.silu(z)

        def forward(**kwargs):
            # The optimized standalone operator can retain the unscaled
            # history product. Include the write in the forward measurement
            # and both saved tensors in the immutability checks.
            if generated and hasattr(mod, "_chunk_scan_fwd_training"):
                return mod._chunk_scan_fwd_training(**kwargs)
            out, hidden = mod._chunk_scan_fwd(**kwargs)
            return out, (hidden,)

        def backward(inputs, outputs, state, seeds):
            (seed,) = seeds
            out_x, *history = state
            if generated:
                saved = {"history": history[0]} if history else {}
                grads = mod._chunk_scan_vjp(**inputs, dout=seed, out_x=out_x, **saved)
                return tuple(
                    g.to(v.dtype) for g, v in zip(grads[: len(inputs)], inputs.values(), strict=True)
                )
            # Same launches and reductions as ChunkScanFn.backward, stopping at CB.
            cb, x, dt, a, query, prev = tuple(inputs.values())[:6]
            D = inputs.get("D")
            if gated:
                dz, seed, dD, da = mod._chunk_scan_bwd_dz(x, inputs["z"], out_x, seed, c, D=D)
            dprev = mod._chunk_scan_bwd_dstates(query, a, seed, dtype=prev.dtype)
            dq = mod._chunk_scan_bwd_dC(prev, a, seed, ngroups=groups).to(query.dtype)
            dcb = mod._chunk_scan_bwd_dcb(x, dt, a, seed, ngroups=groups).to(cb.dtype)
            dx, ddt = mod._chunk_scan_bwd_dx(cb, x, dt, a, seed, D=D)
            if gated:
                da -= ddt * dt
            else:
                da, _ = mod._chunk_scan_bwd_ddAcs_unstable(x, dt, outputs[0], seed, ddt)
            # The raw helpers use FP32 workspaces. ChunkScanFn casts
            # the log gradient and autograd restores the step input dtype.
            grads = (dcb, dx, ddt.to(dt.dtype), da.to(a.dtype), dq, dprev)
            return grads + ((dD, dz) if gated else ())

        parts = ["dstates", "dc", "dcb", "dx"]
        parts = ["dz", *parts] if gated else [*parts, "ddAcs_unstable"]
        return Case(data, oracle, forward, tuple(f"_chunk_scan_bwd_{k}_kernel" for k in parts), backward)

    if op == "angle-dt":
        packed, final = config == "packed", config != "plain"
        b, t, h, n = 1 if packed else 2, 149, 3, 13
        lengths = (11, 75, 63) if packed else None
        data = {"angle": rand(b, t, h, n), "dt": 0.001 + 0.039 * torch.rand(b, h, t)}
        if final:
            data["init_state"] = torch.randn(len(lengths) if packed else b, h, n)
        if packed:
            data["cu_seqlens"] = torch.tensor([0, 11, 86, t], dtype=torch.int32)
        return angle_case(data, final=final, lengths=lengths)

    if op == "segsum":
        from mamba_ssm.ops.triton.mamba3 import mamba3_mimo_utils as mod

        c = 32 if config == "default" else 16
        # TileLang's accumulated decay and its Triton exp consumers use FP32.
        data = {"da": -0.005 - torch.rand(2, 4, 2048 if large else 3 * c) * 0.1}

        def oracle(da):
            x = da.unflatten(-1, (-1, c))
            prefix = x.cumsum(-1)
            suffix = F.pad(x.flip(-1).cumsum(-1).flip(-1)[..., 1:], (0, 1))
            # Independent log ratio for nonpositive increments.
            seg = (prefix.unsqueeze(-1) - prefix.unsqueeze(-2)).tril()
            return prefix.flatten(-2), suffix.flatten(-2), seg

        def consumer(prefix, suffix, seg):
            return prefix.exp(), suffix.exp(), seg.exp().transpose(-1, -2)

        def forward(da):
            return mod.compute_dacs_segsum_triton(da, c), ()

        def backward(inputs, outputs, state, seeds):
            prefix, suffix, seg = outputs
            gp, gs, gm = seeds
            return mod.bwd_dadt_fused_triton(gm, seg, gp, gs, prefix, suffix, c)

        return Case(
            data,
            oracle,
            forward,
            ("bwd_dadt_cumsum_fused_kernel", "bwd_segsum_dadt_kernel"),
            backward,
            consumer=consumer,
        )

    if op == "segsum-varlen":
        from mamba_ssm.ops.triton.mamba3 import mamba3_mimo_utils as mod

        c = 16
        bounds = (0, 13, 45, 68, 73) if config == "default" else (0, 32, 48)
        if large:
            bounds = (0, 253, 765, 1460, 2041) if config == "default" else (0, 512, 2048)
        data = {
            "da": -0.005 - torch.rand(1, 4, bounds[-1]) * 0.1,
            "cu_seqlens": torch.tensor(bounds, dtype=torch.int32),
        }

        def oracle(da, cu_seqlens):
            prefix, suffix = [], []
            slots = da.shape[-1] // c + len(bounds) - 1
            matrix = da.new_zeros(1, 4, slots, c, c)
            for i, (start, end) in enumerate(itertools.pairwise(bounds)):
                size = end - start
                x = F.pad(da[..., start:end], (0, -size % c)).unflatten(-1, (-1, c))
                p = x.cumsum(-1)
                s = F.pad(x.flip(-1).cumsum(-1).flip(-1)[..., 1:], (0, 1))
                prefix.append(p.flatten(-2)[..., :size])
                suffix.append(s.flatten(-2)[..., :size])
                offset = start // c + i
                matrix[:, :, offset : offset + x.shape[2]] = (p.unsqueeze(-1) - p.unsqueeze(-2)).tril()
            return torch.cat(prefix, -1), torch.cat(suffix, -1), matrix

        def consumer(prefix, suffix, seg):
            return prefix.exp(), suffix.exp(), seg.exp().transpose(-1, -2)

        def forward(da, cu_seqlens):
            return mod.compute_dacs_segsum_triton_varlen(da, c, cu_seqlens), ()

        def backward(inputs, outputs, state, seeds):
            prefix, suffix, seg = outputs
            gp, gs, gm = seeds
            return mod.bwd_dadt_fused_triton_varlen(gm, seg, gp, gs, prefix, suffix, c, inputs["cu_seqlens"])

        return Case(
            data,
            oracle,
            forward,
            ("bwd_dadt_cumsum_fused_kernel_varlen", "bwd_segsum_dadt_kernel_varlen"),
            backward,
            active=("da",),
            consumer=consumer,
        )

    if op == "siso":
        if __package__:
            from .siso import make_siso
        else:
            from siso import make_siso
        return make_siso(Case, config, dtype, generated)

    raise ValueError(op)


def angle_case(data, *, final, lengths=None):
    """Shared binding and oracle for standard cases and the modulo-boundary diagnostic."""
    import math

    import torch
    from mamba_ssm.ops.triton.mamba3.angle_dt import angle_dt_bwd, angle_dt_fwd

    packed = lengths is not None
    active = tuple(k for k in data if k != "cu_seqlens")

    def oracle(angle, dt, init_state=None, cu_seqlens=None):
        v = angle.tanh() * math.pi * dt.transpose(1, 2).unsqueeze(-1)
        parts = v.squeeze(0).split(lengths) if packed else v.unbind()
        sums = []
        for i, part in enumerate(parts):
            a = part.cumsum(0) + (init_state[i] if init_state is not None else 0)
            sums.append(torch.remainder(a, 2 * math.pi))
        full = torch.cat(sums).unsqueeze(0) if packed else torch.stack(sums)
        return (full, torch.stack([s[-1] for s in sums])) if final else full

    def forward(**values):
        return angle_dt_fwd(**values, chunk_size=64, return_output_state=final), ()

    def backward(inputs, outputs, state, seeds):
        grads = angle_dt_bwd(
            seeds[0],
            inputs["angle"],
            inputs["dt"],
            "init_state" in inputs,
            64,
            seeds[1] if final else None,
            inputs.get("cu_seqlens"),
        )
        return grads[: len(active)]

    return Case(data, oracle, forward, ("angle_dt_bwd_kernel",), backward, active)
