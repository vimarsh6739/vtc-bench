"""Order statistics. Verify discrete positions before interpreting the VJP."""

if __package__:
    from .contracts import Case, autograd_case
else:
    from contracts import Case, autograd_case

OPS = (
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
