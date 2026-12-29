"""Alternate logarithmic implementations of real inverse hyperbolic functions."""

from importlib import import_module

if __package__:
    from .contracts import Case
else:
    from contracts import Case

OPS = (
    "arcsinh",
    "arcsinh_inplace",
    "arccosh_stable",
    "arccosh_rank",
    "arccosh_flat",
    "arccosh_strided",
)


def make(op, config, rand, generated):
    import torch

    x = rand(67, 83) if config == "tail" else rand(128, 512)
    sine = op.startswith("arcsinh")
    over = op.endswith("inplace")
    stable = op == "arccosh_stable"
    name = (
        ("arcsinh_" if over else "arcsinh")
        if sine
        else ("arccosh" if stable else "arccosh_")
    )
    m = import_module("flag_gems.ops." + name)
    if sine:
        x[0, :5] = x.new_tensor([0.0, 0.25, -0.25, 1.0, -1.0])
    else:
        x = x.abs() + 1.25

    def gap(t):
        return torch.empty_strided(
            t.shape, (2 * t.shape[-1] + 5, 2), device=t.device, dtype=t.dtype
        ).copy_(t)

    def forward(t):
        if sine:
            return getattr(m, name)(t.clone() if over else t)
        if stable:
            out = torch.empty_like(t)
            kw = dict(TRITON_MATH=True) if generated else {}
            m.arccosh_stable_kernel[((t.numel() + 1023) // 1024,)](
                t, out, t.numel(), BLOCK_SIZE=1024, **kw
            )
            return out
        z = gap(t) if op == "arccosh_strided" else t.clone()
        if op == "arccosh_flat":
            # The fast-path Python cache calls compiled.run directly, bypassing
            # launch_metadata. Issue the same specialization via its JIT.
            n = z.numel()
            if generated:
                grid, opts = m._flat_config(z, n)
            else:
                width = m._BLOCK_WIDE if z.element_size() <= 2 else m._BLOCK
                grid = (min((n + width - 1) // width, m._MAX_GRID),)
                opts = (n >= 2147483648, n % width == 0, z.element_size() <= 2, width)
            m._arccosh_flat[grid](z, n, *opts, num_warps=m._NUM_WARPS)
            return z
        return m.arccosh_func(z, out0=z) if op == "arccosh_rank" else m.arccosh_(z)

    def backward(xs, ys, dy):
        t, g = xs[0], dy[0]
        if sine:
            if generated:
                return m.primal_vjp(g, t)
            from flag_gems.ops.asinh import _asinh_backward

            return _asinh_backward(t, g)
        if op == "arccosh_strided":
            t = gap(t)
        if generated:
            return getattr(m, op.split("_")[-1] + "_vjp")(g, t)
        from flag_gems.ops.acosh import acosh_backward

        return acosh_backward(g, t)

    return Case(
        dict(x=x), ("x",), forward, torch.asinh if sine else torch.acosh, backward
    )
