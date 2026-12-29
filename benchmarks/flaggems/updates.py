"""Rank-one updates, two-input overwrites and stochastic rectifiers."""

from importlib import import_module

if __package__:
    from .activation import _philox
    from .contracts import Case
else:
    from activation import _philox
    from contracts import Case

OPS = (
    "addr_inplace",
    "hypot_inplace",
    "hypot_inplace_left",
    "hypot_inplace_right",
    "rrelu_eval_inplace",
    "rrelu_train_inplace",
)


def make(op, config, rand, generated):
    import torch
    import flag_gems as fg

    rows, cols = (67, 73) if config == "tail" else (128, 256)
    x = rand(rows, cols)
    name = op.split("_")[0]
    m = import_module("flag_gems.ops." + name + "_")
    if name == "addr":
        kw = dict(alpha=0.75, beta=-0.5)

        def backward(xs, ys, dy):
            if generated:
                return m.inplace_vjp(dy[0], *xs, **kw)
            return fg.addr_backward(dy[0], *xs[1:], **kw)

        return Case(
            dict(x=x, u=rand(rows), v=rand(cols)),
            ("x", "u", "v"),
            lambda x, u, v: m.addr_(x.clone(), u, v, **kw),
            lambda x, u, v: torch.addr(x, u, v, **kw),
            backward,
        )
    if name == "hypot":
        y = rand(rows, cols)
        x[::13] = 0.0
        y[::13] = x[::13] + 0.25
        y[(x == 0) & (y == 0)] = 1.0
        needs = ("right" not in op, "left" not in op)

        def backward(xs, ys, dy):
            if generated:
                parts = m.inplace_vjp(dy[0], *xs, ys[0], needs=needs)
                return tuple(g for g in parts if g is not None)
            from flag_gems.ops.hypot import _hypot_backward

            return tuple(
                _hypot_backward(dy[0], t, ys[0]) for t, on in zip(xs, needs) if on
            )

        active = tuple(t for t, on in zip(("x", "y"), needs) if on)
        return Case(
            dict(x=x, y=y),
            active,
            lambda x, y: m.hypot_(x.clone(), y),
            torch.hypot,
            backward,
            handwritten_launches=sum(needs),
        )
    x = x.flatten()
    x[::47] = 0.0
    low, high = 0.125, 0.375
    training = "train" in op
    seed = torch.initial_seed()
    offset = 1236
    n = x.numel()
    grid = ((n + 4095) // 4096,)
    slopes = (
        low + _philox(n, 1024, seed, offset).double() * (high - low)
        if training
        else 0.25
    )

    def forward(t):
        z = t.clone()
        if training:
            m.rrelu_train_kernel[grid](z, z, n, low, high, seed, offset, BLOCK=1024)
            return z
        return m._rrelu_eval_(z, low, high)

    def backward(xs, ys, dy):
        t, g = xs[0], dy[0]
        if generated:
            if training:
                return m.train_vjp(g, t, low, high, seed, offset)
            return m.eval_vjp(g, t, low, high)
        noise = t
        if training:
            # The overwritten training launch returns no effective slopes.
            # Charge recovery using the identical block size and counters.
            draw = import_module(
                "flag_gems.ops.rrelu_with_noise"
            )._rrelu_with_noise_train_kernel.fn
            noise = torch.empty_like(t)
            draw[grid](
                t, noise, torch.empty_like(t), n, low, high, seed, offset, BLOCK=1024
            )
        return fg.rrelu_with_noise_backward(g, t, noise, low, high, training)

    return Case(
        dict(x=x),
        ("x",),
        forward,
        lambda t: torch.where(t > 0, t, t * slopes),
        backward,
        handwritten_launches=2 if training else 1,
    )
