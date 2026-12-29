"""Isolate block totals and check complete wide cumulative scans."""

if __package__:
    from .contracts import Case
else:
    from contracts import Case

OPS = (
    "cumsum_blocks",
    "cumprod_blocks",
    "cumsum_rows_long",
    "cumprod_rows_long",
    "cumsum_flat_long",
    "cumprod_flat_long",
    "cumsum_axis_long",
    "cumprod_axis_long",
)


def make(op, config, rand, generated):
    import torch
    from importlib import import_module
    from types import SimpleNamespace

    name, kind = op.split("_", 1)
    m = import_module("flag_gems.ops." + name)
    product = name == "cumprod"
    tail = config == "tail"
    tile = 256
    steps = 1 if tail else 2
    groups = 3 if tail else 8
    shape = {
        "blocks": (7 if tail else 32, groups * tile * steps),
        "rows_long": (3, 16517) if tail else (4, 32768),
        "flat_long": (5141,) if tail else (8192,),
        "axis_long": (2, 4109, 3) if tail else (4, 8192, 8),
    }[kind]
    dim = 0 if len(shape) == 1 else 1
    x = rand(*shape)
    if product:
        # Signed, well-conditioned long products. Sparse exact reciprocal
        # pairs also bound all the partial products in a striped reduction.
        x = x.sign()
        x.movedim(dim, -1)[..., ::254] *= 0.5
        x.movedim(dim, -1)[..., 127::254] *= 2
        if kind == "blocks":
            x[0, 7] = 0
            x[1, 17:19] = 0
        if kind == "axis_long" and tail:
            x[0, 149, 0] = 0
            x[1, 2199:2201, 2] = 0

    if kind == "blocks":
        save = {}

        def parts(x):
            return x.view(len(x), groups, tile * steps)

        def forward(a):
            y = a.new_empty(len(a), groups)
            if product:
                kernel = m.reduce_then_scan_block_product_kernel_row
                if not generated:
                    pm = import_module("flag_gems.ops.prod")
                    t = parts(a)
                    save["zeros"] = pm.reduce_values(t, -1, False, product=True)[2]
                    save["plan"] = pm.make_product_plan(t, -1, False)
            else:
                kernel = m.reduce_then_scan_block_sum_kernel_row
            kernel[(len(a), groups, 1)](a, y, a.size(1), steps, tile, num_warps=4)
            return y

        def backward(xs, ys, dy):
            a, g = xs[0], dy[0]
            if generated:
                return m.block_totals_vjp(g, a, tile, steps)
            t = parts(a)
            if product:
                return save["plan"](t, g, ys[0], save["zeros"]).view_as(a)
            from flag_gems.ops.sum import _sum_input_grad

            ctx = SimpleNamespace(
                input_shape=t.shape, input_dtype=a.dtype, keep_shape=(len(a), groups, 1)
            )
            return _sum_input_grad(ctx, g).view_as(a)

        def oracle(a):
            return parts(a).prod(-1) if product else parts(a).sum(-1)

        return Case({"x": x}, ("x",), forward, oracle, backward)

    def forward(a):
        y = torch.empty_like(a)
        if kind == "flat_long":
            m.scan_then_fan_col(a, y, a.numel(), a.dtype)
        elif kind == "axis_long":
            m.scan_then_fan(a, y, *shape, a.dtype)
        else:
            m.reduce_then_scan_row(a, y, *shape, a.dtype)
        return y

    def backward(xs, ys, dy):
        a, g = xs[0], dy[0]
        if generated:
            if kind == "rows_long":
                return m.long_rows_vjp(g, a, ys[0])
            if kind == "flat_long":
                return m.flat_with_carry_vjp(g, a)
            return m.axis_with_carry_vjp(g, a, dim)
        if product:
            return m.cumprod_backward(g, a, dim, ys[0])
        from flag_gems.ops.cumsum_backward import cumsum_backward

        return cumsum_backward(g, a, dim)

    return Case(
        {"x": x},
        ("x",),
        forward,
        lambda a: getattr(torch, name)(a, dim),
        backward,
        handwritten_launches=1 if product else 2,
        generated_launches=3,
        replay_launches=2 if product else 0,
    )
