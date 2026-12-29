"""Scatter and gather cases with explicit layout and index contracts."""

if __package__:
    from .contracts import Case, autograd_case
else:
    from contracts import Case, autograd_case

OPS = (
    "put_source",
    "put",
    "put_add",
    "put_complex",
    "put_bfloat",
    "as_strided_full",
    "as_strided_scatter",
    "max_unpool2d",
    "max_unpool3d",
    "max_unpool3d_staged",
    "select_scatter",
    "select_expand",
    "select_storage",
    "slice_scatter",
    "slice_storage",
)


def make(op, config, rand, generated):
    from importlib import import_module
    import torch

    tail = config == "tail"
    if op.startswith(("slice_", "select_")):
        select = op.startswith("select_")
        name = "select_scatter" if select else "slice_scatter"
        mod = import_module("flag_gems.ops." + name)
        fn = getattr(mod, name + "_vtc" if generated else name)
        oracle = getattr(torch, name)
        spec = (-2, -2) if select else (-2, -6, -1, 2)
        n = 223 if tail else 32768
        shapes = (11, 17, 67) if tail else (64, 128, 128)

        def layout(x):
            if op == "select_expand":
                return x.expand(shapes)
            if op == "slice_storage":
                # Non-overlapping, but a mixed-radix stride decoder cannot
                # map every storage address back to a logical coordinate.
                return x.as_strided((2, 3, n), (3, 2, 8))
            return x

        if op == "select_expand":
            x = rand(1, *shapes[1:])
        elif op == "select_storage":
            x = rand(*shapes).transpose(0, 1)
        elif op == "slice_storage":
            x = rand(n * 8)
        else:
            x = rand(*shapes)
        view = layout(x)
        src = rand(*(view.select(*spec).shape if select else view[:, -6:-1:2, :].shape))
        return autograd_case(
            {"x": x, "src": src},
            ("x", "src"),
            lambda x, s: fn(layout(x), s, *spec),
            lambda x, s: oracle(layout(x), s, *spec),
            generated_launches=2 if op.endswith(("expand", "storage")) else 1,
            kernel_scope=op not in ("select_expand", "slice_storage"),
        )
    if op.startswith("max_unpool"):
        import torch.nn.functional as F

        is2 = op == "max_unpool2d"
        name = "max_unpool2d" if is2 else "max_unpool3d"
        if is2:
            shape = (3, 5, 34, 46) if tail else (8, 16, 128, 128)
        elif op.endswith("_staged"):
            shape = (1, 2, 8, 10, 14) if tail else (1, 2, 16, 16, 16)
        else:
            shape = (2, 3, 18, 22, 12) if tail else (4, 16, 32, 32, 32)
        pool = F.max_pool2d if is2 else F.max_pool3d
        sample = rand(*shape)
        x, idx = pool(sample.float(), 2, return_indices=True)
        x = x.to(sample.dtype)
        fn = getattr(import_module("flag_gems.ops." + name), name)
        oracle = getattr(F, name)

        def primal(x, idx):
            return (
                fn(x, idx, shape[-2:]) if is2 else fn(x, idx, 2, output_size=shape[-3:])
            )

        return autograd_case(
            {"x": x, "indices": idx},
            ("x",),
            primal,
            lambda x, i: oracle(x, i, 2, output_size=shape),
        )
    if op in ("as_strided_full", "as_strided_scatter"):
        module = import_module("flag_gems.ops.as_strided_scatter")
        fn = module.as_strided_scatter_vtc if generated else module.as_strided_scatter
        shape = (7, 97) if tail else (512, 1024)
        full = op == "as_strided_full"
        size = shape if full else (shape[0], shape[1] // 3)
        stride = (shape[1], 1 if full else 3)
        base = 0 if full else 1

        def oracle(x, s):
            z = x.clone()
            z.as_strided(size, stride, base).copy_(s)
            return z

        values = {"x": rand(*shape), "src": rand(*size)}
        if not generated:
            if __package__:
                from .compat import explicit_tuples
            else:
                from compat import explicit_tuples
            original = explicit_tuples(
                module.as_strided_scatter_backward, "as_strided_scatter_backward_kernel"
            )

            def backward(xs, ys, dy):
                return original(dy[0], *xs, size, stride, base)[1]

            return Case(
                values,
                ("src",),
                lambda x, s: fn(x, s, size, stride, base),
                oracle,
                backward,
                capture_graph=full,
            )
        return autograd_case(
            values,
            ("src",),
            lambda x, s: fn(x, s, size, stride, base),
            oracle,
            replay_launches=int(not full),
            capture_graph=full,
        )
    if op.startswith("put"):
        module = import_module("flag_gems.ops.put")
        fn = module.put_vtc if generated else module.put
        add = op in ("put_add", "put_bfloat")
        parts = op == "put_complex"
        only = op == "put_source"
        n, k = (4963, 137) if tail else (65536, 1024)
        index = torch.randperm(n)[:k].clone()
        if add:
            index[1::4] = index[::4][: index[1::4].numel()]
        index[::3] -= n

        def call(f, x, i, src):
            if parts:
                result = f(
                    torch.view_as_complex(x),
                    i,
                    torch.view_as_complex(src),
                    accumulate=add,
                )
                return torch.view_as_real(result)
            return f(x, i, src, accumulate=add)

        shape = (2,) if parts else ()
        return autograd_case(
            {"x": rand(n, *shape), "index": index, "src": rand(k, *shape)},
            ("src",) if only else ("x", "src"),
            lambda *a: call(fn, *a),
            lambda *a: call(torch.put, *a),
            generated_launches=1 if only else 4 if op == "put_bfloat" else 2,
        )
    raise KeyError(op)
