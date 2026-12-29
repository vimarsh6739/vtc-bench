"""Mamba-3 SISO after the separate angle scan, including optional terminal states."""


def recurrence(
    Q,
    K,
    V,
    ADT,
    DT,
    Trap,
    Q_bias,
    K_bias,
    Angles,
    D=None,
    Z=None,
    init_ssm=None,
    init_k=None,
    init_v=None,
    cu_seqlens=None,
):
    """Token-wise FP64 trapezoidal recurrence independent of the chunked implementation."""
    import torch
    from torch.nn import functional as F

    batch, length, heads, p = V.shape
    n = Q.shape[-1]
    theta = F.pad(Angles, (0, n // 2 - Angles.shape[-1]))
    sin, cos = theta.sin(), theta.cos()

    def rotary(x, bias):
        pre = x.repeat_interleave(heads // x.shape[2], 2) + bias
        a, b = pre[..., 0::2], pre[..., 1::2]
        return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2)

    q, k = rotary(Q, Q_bias), rotary(K, K_bias)
    bounds = cu_seqlens.tolist() if cu_seqlens is not None else None
    outputs, states, keys, values = [], [], [], []
    for seq in range(batch if bounds is None else len(bounds) - 1):
        b = seq if bounds is None else 0
        start, end = (0, length) if bounds is None else bounds[seq : seq + 2]
        state = V.new_zeros(heads, p, n) if init_ssm is None else init_ssm[seq]
        prev = 0 if init_ssm is None else init_v[seq, :, :, None] * init_k[seq, :, None, :]
        out = []
        # Split time once. Indexing each token separately would make
        # autograd scatter a full-length zero tensor on every step.
        block = slice(start, end)
        delta = DT[b, :, block].T[..., None, None]
        gate = Trap[b, :, block].T[..., None, None].sigmoid()
        decay = ADT[b, :, block].T[..., None, None].exp()
        z = F.silu(Z[b, block]).unbind() if Z is not None else None
        tokens = (q[b, block], k[b, block], V[b, block], delta, gate, decay)
        for i, (query, key, value, step, weight, factor) in enumerate(
            zip(*(tensor.unbind() for tensor in tokens), strict=True)
        ):
            now = value.unsqueeze(-1) * key.unsqueeze(-2)
            state = (state + step * (1 - weight) * prev) * factor + step * weight * now
            y = (state * query.unsqueeze(-2)).sum(-1)
            if D is not None:
                y = y + value * D[:, None]
            if z is not None:
                y = y * z[i]
            out.append(y)
            prev = now
        outputs.append(torch.stack(out))
        states.append(state)
        keys.append(k[b, end - 1])
        values.append(V[b, end - 1])
    ys = torch.stack(outputs) if bounds is None else torch.cat(outputs).unsqueeze(0)
    return ys, torch.stack(states), torch.stack(keys), torch.stack(values)


def long_inputs(dtype):
    """One upstream-sized Q/K group. Use rounded scan values as independent inputs."""
    import math

    import torch
    from torch.nn import functional as F

    b, t, h, g, n, p = 1, 2345, 8, 1, 128, 64

    def rand(*shape):
        return torch.randn(*shape).to(dtype)

    q, k = (F.rms_norm(rand(b, t, g, n), (n,)) for _ in range(2))
    dt = 0.001 * 100.0 ** torch.rand(b, h, t)
    angles = rand(b, t, h, n // 4).double().tanh() * (math.pi * dt.double().transpose(1, 2).unsqueeze(-1))
    theta = (angles.cumsum(1) + torch.randn(b, 1, h, n // 4)).remainder(2 * math.pi)
    return {
        "Q": q,
        "K": k,
        "V": rand(b, t, h, p),
        "ADT": -(1.0 + 15.0 * torch.rand(b, h, t)) * dt,
        "DT": dt,
        "Trap": torch.rand(b, h, t).to(dtype),
        "Q_bias": rand(h, n),
        "K_bias": rand(h, n),
        "Angles": theta.to(dtype),
        "D": torch.ones(h),
        "Z": rand(b, t, h, p),
        "init_ssm": torch.randn(b, h, p, n),
        "init_k": torch.randn(b, h, n),
        "init_v": torch.randn(b, h, p),
    }


def make_siso(Case, config, dtype, generated):
    import torch
    from mamba_ssm.ops.triton.mamba3 import mamba3_siso_fwd as mod

    plain, packed = config == "plain", config == "packed"
    b, c, h, g, n, p = 1, 32, 4, 2, 32, 32
    wide = config == "wide"
    if wide:
        # Upstream head and chunk dimensions with a short, partial last chunk.
        c, h, g, n, p = 64, 2, 1, 128, 64
    length = c if plain else (c + 3 if wide else 2 * c + 3)
    boundaries = [0, 19, length]
    sequences = len(boundaries) - 1 if packed else b

    def rand(*shape, scale=1.0, typ=dtype):
        return (torch.randn(shape) * scale).to(typ)

    if config == "long":
        c = 64
        data = long_inputs(dtype)
    else:
        data = {
            "Q": rand(b, length, g, n, scale=0.3),
            "K": rand(b, length, g, n, scale=0.3),
            "V": rand(b, length, h, p, scale=0.5),
            "ADT": -0.01 - 0.05 * torch.rand(b, h, length),
            "DT": 0.02 + 0.08 * torch.rand(b, h, length),
            "Trap": rand(b, h, length),
            "Q_bias": rand(h, n, scale=0.05, typ=torch.float32),
            "K_bias": rand(h, n, scale=0.05, typ=torch.float32),
            "Angles": rand(b, length, h, n // 4, scale=0.4),
        }
        if not plain:
            data.update(
                D=rand(h, scale=0.25, typ=torch.float32),
                Z=rand(b, length, h, p),
                init_ssm=rand(sequences, h, p, n, scale=0.025, typ=torch.float32),
                init_k=rand(sequences, h, n, scale=0.3, typ=torch.float32),
                init_v=rand(sequences, h, p, scale=0.5, typ=dtype if wide else torch.float32),
            )
    active = tuple(data)
    if packed:
        data["cu_seqlens"] = torch.tensor(boundaries, dtype=torch.int32)

    def oracle(**kwargs):
        all_ys = recurrence(**kwargs)
        return all_ys[:1] if plain else all_ys

    def args(inputs):
        return tuple(
            inputs[name] for name in ("Q", "K", "V", "ADT", "DT", "Trap", "Q_bias", "K_bias", "Angles")
        ) + (
            inputs.get("D"),
            inputs.get("Z"),
            None if plain else (inputs["init_ssm"], inputs["init_k"], inputs["init_v"]),
        )

    def forward(**inputs):
        out, *saved, states = mod.mamba3_siso_fwd(
            *args(inputs),
            chunk_size=c,
            store_states_adt_outv=not generated,
            return_final_states=not plain,
            cu_seqlens=inputs.get("cu_seqlens"),
        )
        return ((out,) if plain else (out, *states)), (() if generated else tuple(saved))

    def backward(inputs, outputs, state, seeds):
        cu = inputs.get("cu_seqlens")
        if generated:
            grads = mod._siso_vjp(
                *args(inputs),
                dout=seeds[0],
                chunk_size=c,
                cu_seqlens=cu,
                final_seeds=None if plain else seeds[1:],
            )
        else:
            grads = handwritten(*args(inputs), state, seeds, cu, c)
        return tuple(g.to(inputs[name].dtype) for name, g in zip(active, grads[: len(active)], strict=True))

    parts = ["dqkv", "rotary_bias_angles"]
    if not plain:
        parts = ["dzdo", *parts, "dk_state_post"]
    parts.append("ddt_dtrap_dinput_states")
    return Case(data, oracle, forward, tuple("mamba3_siso_bwd_kernel_" + p for p in parts), backward, active)


def handwritten(Q, K, V, ADT, DT, Trap, Q_bias, K_bias, Angles, D, Z, initial, state, seeds, cu, c):
    """Upstream _Mamba3Function.backward, stopping at the angle-scan boundary."""
    from mamba_ssm.ops.triton.mamba3 import mamba3_siso_bwd as bwd

    out_v, history, da_cs, da_sum, q_rot, k_scaled, qk, scale, gamma = state
    dout = seeds[0]
    ds, dk, dv = seeds[1:] if len(seeds) > 1 else (None,) * 3
    dz = None
    if Z is not None:
        dz, dout = bwd.compute_dzdo(dout, Z, out_v, chunk_size=c)
    dq_mid, dk_mid, dV, dADT, dqk, dD, din = bwd.compute_dqkv(
        q=q_rot,
        k=k_scaled,
        v=V,
        da_cs=da_cs,
        da_cs_sum=da_sum,
        qk_dot=qk,
        SSM_States=history,
        do=dout,
        d_ossm_state=ds,
        d_ov_state=dv,
        D=D,
        chunk_size=c,
        has_input_state=initial is not None,
        Cu_Seqlens=cu,
    )
    dQ, dK, dqb, dkb, dangles, dscale, dgamma = bwd.compute_dqktheta(
        q=Q,
        k=K,
        scale=scale,
        gamma=gamma,
        q_bias=Q_bias,
        k_bias=K_bias,
        angles=Angles,
        dq_in=dq_mid,
        dk_in=dk_mid,
        dqk=dqk,
        d_ok_state=dk,
        chunk_size=c,
        Cu_Seqlens=cu,
    )
    ddt, dtrap, dstate, dki, dvi = bwd.compute_ddt_dtrap_dinput_states(
        dscale=dscale,
        dgamma=dgamma,
        dt=DT,
        trap=Trap.float(),
        d_issm_state=din if initial is not None else None,
        input_k_state=initial[1] if initial is not None else None,
        input_v_state=initial[2] if initial is not None else None,
        Cu_Seqlens=cu,
    )
    return dQ, dK, dV, dADT, ddt, dtrap, dqb, dkb, dangles, dD, dz, dstate, dki, dvi
