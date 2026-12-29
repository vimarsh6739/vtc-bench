"""Ordinary division kernels, including rank-zero and strided tensor launches."""

from importlib import import_module
from types import SimpleNamespace

if __package__:
    from .contracts import Case
else:
    from contracts import Case

PLANS = {
    "true_divide_flat": "flat",
    "true_divide_general": "general",
    "true_divide_inplace": "iflat",
    "true_divide_inplace_scalar": "iscalar",
    "true_divide_inplace_tensor": "istensor",
    "true_divide_inplace_generic": "igeneric",
    "div_ts": "ts",
    "div_st": "st",
}
OPS = (
    "true_divide_flat",
    "true_divide_general",
    "true_divide_inplace",
    "true_divide_inplace_scalar",
    "true_divide_inplace_tensor",
    "true_divide_inplace_generic",
    "div_ts",
    "div_ts_double",
    "div_st",
    "div_st_double",
)


def make(op, config, rand, generated):
    import torch

    plan = PLANS[op.removesuffix("_double")]
    pointwise = plan in ("ts", "st")
    over = plan.startswith("i")
    scalar = plan in ("ts", "st", "iscalar", "istensor")
    rows, cols = (67, 73) if config == "tail" else (128, 256)
    x = rand(cols, rows).t() if plan == "general" else rand(rows, cols)
    y = rand(cols, rows).t() if plan == "igeneric" else rand(rows, cols)
    y = torch.where(y < 0.0, y - 0.5, y + 0.5)
    x[0, :3] = x.new_tensor([0.0, -0.25, 1.0])
    if plan == "st":
        x = x.new_tensor(1.25)
    elif scalar:
        y = x.new_tensor(1.25)
    needs = (plan != "st", plan not in ("ts", "iscalar"))
    active = tuple(k for k, on in zip(("x", "y"), needs) if on)
    m = import_module(
        "flag_gems.ops."
        + ("div" if pointwise else "true_divide_" if over else "true_divide")
    )

    def forward(a, b):
        if pointwise:
            return m.true_divide(a, 1.25) if plan == "ts" else m.true_divide(1.25, b)
        if not over:
            return m.run(a, b)
        # Issue the same specialization through the JIT so that the
        # cached raw CUDA launcher cannot bypass the dispatch trace.
        z = a.clone()
        n = a.numel()
        blk = m._blk_for(n)
        grid = m._grid_for(n, blk)
        kw = dict(BLOCK=blk, num_warps=m._NUM_WARPS)
        if plan == "igeneric":
            shape = (1,) * (m._MAXD - z.ndim) + tuple(z.shape)
            xs = (0,) * (m._MAXD - z.ndim) + tuple(z.stride())
            ys = (0,) * (m._MAXD - b.ndim) + tuple(b.stride())
            m._true_div_generic[grid](z, b, n, *shape, *xs, *ys, **kw)
        else:
            fn = getattr(m, "_true_div_" + plan[1:])
            fn[grid](z, 1.25 if plan == "iscalar" else b, n, EVEN=n % blk == 0, **kw)
        return z

    def backward(xs, ys, dy):
        a, b = xs
        g = dy[0]
        if not generated:
            from flag_gems.ops.div_backward import DivFunction

            ctx = SimpleNamespace(saved_tensors=xs, needs_input_grad=needs)
            return tuple(t for t in DivFunction.backward(ctx, g) if t is not None)
        if pointwise:
            return m.ts_vjp(g, a, 1.25) if plan == "ts" else m.st_vjp(g, 1.25, b)
        if plan == "iscalar":
            return m.scalar_vjp(g, a, 1.25)
        fn = {
            "flat": "flat",
            "general": "general",
            "iflat": "flat",
            "istensor": "scalar_tensor",
            "igeneric": "generic",
        }[plan]
        return getattr(m, fn + "_vjp")(g, a, b)

    enabled = (
        ("mul", "mul_scalar", "neg", "true_divide", "div", "sum_dim", "sum")
        if scalar
        else ()
    )
    launches = 7 if scalar else 1
    if op.endswith("_double"):
        # The registered true_divide kernels narrow both operands to
        # FP32. The original callback requests torch division, which
        # keeps doubles when the override is absent. Time that call too.
        enabled = ("mul", "mul_scalar", "neg", "sum_dim", "sum")
        launches = 4
    return Case(
        dict(x=x, y=y),
        active,
        forward,
        torch.div,
        backward,
        handwritten_launches=launches,
        registered_ops=enabled,
    )
