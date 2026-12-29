"""Order statistics. Verify discrete positions before interpreting the VJP."""

if __package__:
    from .contracts import Case, autograd_case
else:
    from contracts import Case, autograd_case

OPS = (
    "mode",
    "mode_even",
    "mode_inner",
    "cummax_staged",
    "cummax_staged_abc",
    "cummin_staged",
    "cummin_staged_abc",
    "cummax_part",
    "cummax_part_abc",
    "cummin_part",
    "cummin_part_abc",
    "cummax",
    "cummax_abc",
    "cummin",
    "cummin_abc",
    "nanmedian_small",
    "nanmedian_global",
    "nanmedian_radix",
    "nanmedian_radix_global",
    "median_flat",
    "median_global",
    "median_global_half",
    "median_global_double",
    "median_direct",
    "median_sort",
    "median_rows",
    "median_strided",
    "median_rows_half",
    "median_strided_half",
    "median_rows_double",
)


def make(op, config, rand, generated):
    from importlib import import_module
    import torch

    tail = config == "tail"
    if op.startswith("mode"):
        mode = import_module("flag_gems.ops.mode").mode
        n = (32 if tail else 128) if op == "mode_even" else (37 if tail else 127)
        shape = (5, n, 7) if op == "mode_inner" else (19 if tail else 64, n)
        x = (rand(*shape) * 3).round() + 0.0
        keepdim = op != "mode"

        def oracle(t):
            # A CPU mode index need not follow a stable sort. Determine
            # the modal value, then independently locate its last occurrence.
            v = t.detach().mode(1, keepdim=True).values
            idx = n - 1 - t.detach().eq(v).flip(1).long().argmax(1, keepdim=True)
            selected = t.gather(1, idx)
            return (selected, idx) if keepdim else (selected.squeeze(1), idx.squeeze(1))

        return autograd_case(
            dict(x=x), ("x",), lambda t: tuple(mode(t, 1, keepdim)), oracle
        )
    if op.startswith(("cummax", "cummin")):
        name = op.split("_")[0]
        m = import_module("flag_gems.ops." + name)
        manual = import_module("flag_gems.ops.cummax")
        fwd = getattr(m, name)
        vjp = (
            m.cummin_backward_vtc
            if generated and name == "cummin"
            else manual.cummaxmin_backward
        )
        abc = op.endswith("_abc")
        n = (137 if tail else 512) if abc else (313 if tail else 1024)
        shape = (3, n, 7) if abc else (n,)
        dim = int(abc)
        x = rand(*shape)
        if "_staged" in op:
            n = (2 if tail else 4) * (512 if abc else 1024)
            x = rand(*((3, n, 7) if abc else (n,)))
            vjp = (
                getattr(m, name + "_staged_backward_vtc")
                if generated
                else manual.cummaxmin_backward
            )
            casts = ("_copy_kernel",) if x.dtype != torch.float32 else ()
            return Case(
                dict(x=x),
                ("x",),
                lambda a: tuple(fwd(a, dim)),
                lambda a: tuple(getattr(a, name)(dim)),
                lambda xs, ys, dy: (vjp(dy[0], xs[0], ys[1], dim),),
                generated_launches=4,
                replay_launches=3,
                preprocess=casts + ("_copy_kernel",),
                postprocess=casts,
                kernel_scope=False,
            )
        if "_part" in op:
            import triton

            kind = name[3:]
            entry = getattr(m, "part_" + kind + ("_abc" if abc else "") + "_kernel")
            block = triton.next_power_of_2(n)
            a, b, c = shape if abc else (1, n, 1)

            def partial(t):
                shape = (a, c) if abc else ()
                val = t.new_empty(shape)
                idx = t.new_empty(shape, dtype=torch.int64)
                sizes = (b, c, 1) if abc else (b,)
                entry[(a, 1, c) if abc else (1,)](
                    t, None, val, idx, *sizes, block, False
                )
                return val, idx

            def ref(t):
                return tuple(z.select(dim, n - 1) for z in getattr(t, name)(dim))

            def partial_vjp(xs, ys, dy):
                if generated:
                    from flag_gems.utils.vtc_cumulative import part_reverse

                    return (part_reverse(entry, xs[0], dy[0], ys[1], (a, b, c), block),)
                fn = getattr(import_module("flag_gems.ops." + kind), kind + "_backward")
                return (fn(dy[0], xs[0], *ys, dim),)

            return Case(dict(x=x), ("x",), partial, ref, partial_vjp)
        casts = ("_copy_kernel",) if x.dtype != torch.float32 else ()
        return Case(
            dict(x=x),
            ("x",),
            lambda a: tuple(fwd(a, dim)),
            lambda a: tuple(getattr(a, name)(dim)),
            lambda xs, ys, dy: (vjp(dy[0], xs[0], ys[1], dim),),
            preprocess=casts,
            postprocess=casts,
        )
    if op.startswith("nanmedian_"):
        m = import_module("flag_gems.ops.nanmedian")
        n = (137 if tail else 256) if "radix" in op else (31 if tail else 64)
        if op.endswith("_global"):
            x = rand(n)
            x[::7] = float("nan")
            x[1::2] = 0.375
            x[2::4] = 0.375
            return autograd_case(
                dict(x=x),
                ("x",),
                m.nanmedian_vtc if generated else m.nanmedian,
                torch.nanmedian,
            )
        rows = 11 if tail else 128
        values = rand(rows, n)
        x = values.argsort(dim=1).to(values.dtype)
        x[:, ::7] = float("nan")
        return autograd_case(
            dict(x=x),
            ("x",),
            lambda a: tuple(m.nanmedian_dim(a, 1)),
            lambda a: tuple(a.nanmedian(1)),
            capture_graph=False,
        )
    if op.startswith("median_"):
        m = import_module("flag_gems.ops.median")
        if op == "median_flat" or op.startswith("median_global"):
            n = 127 if tail else 256
            if op != "median_flat":
                n = 1009 if tail else 2048
            # Force multiple exact copies of the median. Signs, order
            # and multiplicity are deterministic across precisions.
            x = rand(n)
            x[: n // 3] = -x[: n // 3].abs() - 1
            x[n // 3 : 2 * n // 3] = 1 + x[n // 3 : 2 * n // 3].abs()
            x[2 * n // 3 :] = 0.375
            if op == "median_flat":

                def reverse(xs, ys, dy):
                    if generated:
                        return (
                            m.median_global_vjp(
                                dy[0], xs[0], ys[0], entry=m.median_small_flat_kernel
                            ),
                        )
                    return (m._median_backward(dy[0], xs[0], ys[0]),)

                return Case(
                    dict(x=x), ("x",), m._median_small_flat, torch.median, reverse
                )
            return autograd_case(
                dict(x=x), ("x",), m.median_vtc if generated else m.median, torch.median
            )
        dim = 1 if "strided" in op or op == "median_direct" else 2
        n = 73 if tail else 256
        shape = (5, n, 7) if dim == 1 else (5, 7, n)
        if not tail:
            shape = (32, n, 16) if dim == 1 else (32, 16, n)
        data = rand(*shape)
        x = data.argsort(dim).to(data.dtype)

        def oracle(a):
            return tuple(a.median(dim))

        if op in ("median_direct", "median_sort"):
            output_shape = shape[:dim] + shape[dim + 1 :]
            direct = op == "median_direct"
            entry = (
                m.median_small_dim_kernel if direct else m.median_lastdim_sort_kernel
            )

            def forward(a):
                if direct:
                    return m._median_direct_dim(a, dim, output_shape)
                return m._median_lastdim_sort(a, output_shape)

            def backward(xs, ys, dy):
                opts = dict(entry=entry) if generated else {}
                return (
                    m._median_dim_backward(
                        dy[0], ys[1], shape, n, shape[-1] if direct else 1, **opts
                    ),
                )

            return Case(dict(x=x), ("x",), forward, oracle, backward)
        return autograd_case(
            dict(x=x), ("x",), lambda a: tuple(m.median_dim(a, dim)), oracle
        )
    raise KeyError(op)
