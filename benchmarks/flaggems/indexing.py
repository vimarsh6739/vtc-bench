"""Scatter and gather cases with explicit layout and index contracts."""

if __package__:
    from .contracts import Case, autograd_case
else:
    from contracts import Case, autograd_case

OPS = (
    "put_inplace",
    "put_inplace_add",
    "put_inplace_transpose",
    "put_inplace_layout",
    "put_inplace_complex",
    "scatter_reduce_prod_scan",
    "scatter_reduce_sum_2d",
    "scatter_reduce_sum_nd",
    "scatter_reduce_mean_2d",
    "scatter_reduce_mean_nd",
    "scatter_reduce_scalar",
    "scatter_reduce_gather",
    "scatter_reduce_row",
    "scatter_reduce_row_mean",
    "scatter_add",
    "scatter_set",
    "scatter_set_source",
    "topk_single",
    "topk_single_runtime",
    "topk_chunk",
    "topk_chunk_runtime",
    "topk_merge",
    "topk_merge_runtime",
    "sort_bitonic",
    "index_add",
    "index_add_dense",
    "index_add_unique",
    "index_add_bfloat",
    "index_fill_strided",
    "index_fill_value",
    "index_fill",
    "index_fill_both",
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
    if op.startswith("scatter_reduce_"):
        mod = import_module("flag_gems.ops.scatter_reduce")
        if op == "scatter_reduce_prod_scan":
            rows, n, k, cols = (3, 67, 137, 7) if tail else (8, 64, 128, 16)
            x = rand(rows, n, cols)
            src = rand(rows, k, cols)
            index = (
                torch.arange(k)
                .remainder(n - 7)
                .view(1, -1, 1)
                .expand_as(src)
                .contiguous()
            )
            x[:, 0] = 0
            src[:, 1:3] = 0
            src[:, n - 5] = 0

            def primal(a, i, b):
                fn = (
                    mod.scatter_reduce_prod_scan_vtc
                    if generated
                    else mod._scatter_reduce_prod_scan
                )
                return fn(a, 1, i, b, True)

            def vjp(xs, ys, dy):
                x, i, b = xs
                if generated:
                    return torch.autograd.grad(ys[0], (x, b), dy[0], retain_graph=True)
                return mod.scatter_reduce_backward(
                    dy[0], x, 1, i, b, "prod", True, ys[0]
                )

            base = autograd_case(
                dict(x=x, index=index, src=src),
                ("x", "src"),
                primal,
                lambda a, i, b: a.scatter_reduce(1, i, b, "prod", include_self=True),
                handwritten_launches=2,
                preprocess=("_copy_kernel",) * 2,
                postprocess=(
                    ("_copy_kernel",)
                    if x.dtype in (torch.float16, torch.bfloat16)
                    else ()
                ),
            )
            base.backward = vjp
            return base
        fn = mod.scatter_reduce_vtc if generated else mod.scatter_reduce
        if op.endswith(("_2d", "_nd")):
            rows, n, k = (5, 29, 37) if tail else (16, 64, 64)
            cols = 13 if tail else 128
            leading = (rows,) if op.endswith("_nd") else ()
            dim = len(leading)
            reduce = op.split("_")[2]
            mean = reduce == "mean"
            x = rand(*leading, n, cols)
            src = rand(*leading, k, cols)
            index = (
                torch.arange(k)
                .remainder(n - 4)
                .unsqueeze(-1)
                .expand_as(src)
                .contiguous()
            )
            return autograd_case(
                dict(x=x, index=index, src=src),
                ("x", "src"),
                lambda x, i, y: fn(x, dim, i, y, reduce, include_self=True),
                lambda x, i, y: x.scatter_reduce(dim, i, y, reduce, include_self=True),
                handwritten_launches=1 + int(mean),
                generated_launches=1 + int(mean),
                replay_launches=int(mean),
                preprocess=("_copy_kernel",),
                postprocess=(
                    ("_copy_kernel",)
                    if x.dtype in (torch.float16, torch.bfloat16)
                    else ()
                ),
            )
        reduce = "prod"
        include = True
        dim = 1
        if op == "scatter_reduce_scalar":
            x = rand(1).reshape(())
            index = torch.zeros((), dtype=torch.int64)
            src = rand(1).reshape(())
            dim = 0
        else:
            rows = 9 if tail else 128
            n, k = (37, 29) if tail else (64, 64)
            if op == "scatter_reduce_row":
                reduce = "sum"
                n, k = (193, 129) if tail else (512, 512)
            if op == "scatter_reduce_row_mean":
                reduce = "mean"
                n, k = (99, 67) if tail else (256, 128)
                include = False
            x = rand(rows, n)
            src = rand(rows, k)
            # Repeated updates and untouched destinations. Include unary
            # and multiple zero factors in the product comparison.
            index = torch.arange(k).remainder(k // 2).repeat(rows, 1)
            if reduce == "prod":
                x[:, 0] = 0
                src[:, 1:3] = 0
                src[:, k // 2 + 2] = 0
        return autograd_case(
            dict(x=x, index=index, src=src),
            ("x", "src"),
            lambda x, i, y: fn(x, dim, i, y, reduce, include_self=include),
            lambda x, i, y: x.scatter_reduce(dim, i, y, reduce, include_self=include),
            handwritten_launches=2 if reduce == "prod" else 1,
        )
    if op == "scatter_add":
        mod = import_module("flag_gems.ops.scatter_add")
        rows, n, k = (7, 129, 193) if tail else (64, 256, 512)
        x = rand(rows, n)
        index = rand(rows, n).argsort(-1).repeat(1, 2)[:, :k].contiguous()
        src = rand(rows, k)
        return autograd_case(
            dict(x=x, index=index, src=src),
            ("x", "src"),
            lambda x, i, y: mod.scatter_add(x, 1, i, y),
            lambda x, i, y: x.scatter_add(1, i, y),
            preprocess=("_copy_kernel",),
            postprocess=(
                ("_copy_kernel",) if x.dtype in (torch.float16, torch.bfloat16) else ()
            ),
        )
    if op in ("scatter_set", "scatter_set_source"):
        mod = import_module("flag_gems.ops.scatter")
        source_only = op.endswith("_source")
        rows = 9 if tail else 128
        n, k = (173, 67) if tail else (256, 128)
        if not source_only:
            n, k = (523, 313) if tail else (2048, 1024)
        x = rand(rows, n)
        index = rand(rows, n).argsort(-1)[:, :k].contiguous()
        src = rand(rows, k)
        return autograd_case(
            dict(x=x, index=index, src=src),
            ("src",) if source_only else ("x", "src"),
            lambda x, i, y: mod.scatter(x, 1, i, y),
            lambda x, i, y: x.scatter(1, i, y),
            handwritten_launches=1 if source_only else 3,
            generated_launches=1 if source_only else 2,
            preprocess=() if source_only else ("_copy_kernel",),
        )
    if op.startswith("topk_"):
        import triton

        mod = import_module("flag_gems.ops.topk")
        backward = import_module("flag_gems.ops.topk_backward")
        runtime = op.endswith("_runtime")

        def kernel(kind):
            name = "topk_" + kind + "_kernel"
            return getattr(mod, ("_" + name + "_runtime") if runtime else name)

        route = op.split("_")[1]
        chunk = route == "chunk"
        merge = route == "merge"
        rows = 7 if tail else 128
        k = 7 if tail else 16
        if chunk:
            parts = 4
            width = 64 if tail else 256
            n = parts * width
            x = rand(rows, parts, width)
            x = x.argsort(-1).to(x.dtype).reshape(rows, n)
            entry = kernel("stage1")
        elif merge:
            n = 4097 if tail else 8192
            width = 1024
            parts = triton.cdiv(n, width)
            x = rand(rows, n)
            # Supply unique, exactly representable winners, including the
            # single-element tail chunk. The two implementations need not
            # agree on the ordering of ties outside the top k.
            for r in range(rows):
                for i in range(k):
                    x[r, -1 if i == 0 else (37 * r + 487 * i) % (n - 1)] = 32 + i
            entry = kernel("stage2")
        else:
            n = 73 if tail else 256
            x = rand(rows, n)
            x = x.argsort(-1).to(x.dtype)
            entry = kernel("single_stage")

        def forward(a):
            if not runtime and not chunk:
                return mod.topk(a, k, dim=1)
            count = k * parts if chunk else k
            y = a.new_empty((rows, count))
            indices = y.new_empty(y.shape, dtype=torch.int64)
            if chunk:
                entry[(rows, parts)](y, indices, a, k, n, width, True)
            elif merge:
                p = a.new_empty((rows, parts * k))
                idx = p.new_empty(p.shape, dtype=torch.int64)
                kernel("stage1")[(rows, parts)](p, idx, a, k, n, width, True)
                extra = (a, n) if generated else ()
                entry[(rows,)](
                    y,
                    indices,
                    p,
                    idx,
                    1,
                    k,
                    parts * k,
                    triton.next_power_of_2(parts * k),
                    True,
                    *extra,
                )
            else:
                entry[(rows,)](y, indices, a, k, n, triton.next_power_of_2(n), True)
            return y, indices

        def oracle(a):
            if not chunk:
                return a.topk(k)
            vals, idx = a.view(rows, parts, width).topk(k)
            ix = idx + torch.arange(parts).view(1, parts, 1) * width
            return vals.reshape(rows, -1), ix.reshape(rows, -1)

        def reverse(xs, ys, dy):
            if generated and (runtime or chunk):
                opts = dict(chunks=parts, width=width) if chunk else {}
                return backward._reverse_selection(
                    dy[0], ys[1], xs[0].shape, 1, True, entry=entry, **opts
                )
            return backward.topk_backward(dy[0], ys[1], xs[0].shape, 1)

        return Case({"x": x}, ("x",), forward, oracle, reverse, handwritten_launches=3)
    if op == "sort_bitonic":
        import triton
        from flag_gems.ops.sort import sort_kernel, sort_backward

        rows, n = (31, 73) if tail else (1024, 256)
        descending = not tail
        x = rand(rows, n)
        x = x.argsort(dim=-1).to(x.dtype)

        def forward(a):
            y = torch.empty_like(a)
            idx = torch.empty_like(a, dtype=torch.int64)
            sort_kernel[(rows,)](
                a, y, idx, n, triton.next_power_of_2(n), descending, True
            )
            return y, idx

        return Case(
            {"x": x},
            ("x",),
            forward,
            lambda a: torch.sort(a, dim=-1, descending=descending, stable=True),
            lambda xs, ys, dy: sort_backward(dy[0], ys[1], -1),
        )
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
    if op.startswith("put_inplace"):
        module = import_module("flag_gems.ops.put_")
        layout = op.endswith("_layout")
        parts = op.endswith("_complex")
        add = op.endswith("_add")
        extra = (2,) if parts else ()
        x = rand(*((67, 73) if tail else (256, 256)), *extra)
        if layout:
            rank = 10 if tail else 12
            x = rand(*((2,) * rank)).permute(*reversed(range(rank)))
        elif op.endswith("_transpose"):
            x = x.t()
        n = x.numel() // (2 if parts else 1)
        k = 137 if tail else 1024
        index = torch.randperm(n)[:k].clone()
        if add:
            index[1::4] = index[::4][: index[1::4].numel()]
        index[::3] -= n
        source = rand(k, *extra)

        def unpack(t):
            return torch.view_as_complex(t) if parts else t

        def pack(t):
            return torch.view_as_real(t) if parts else t

        def forward(a, i, v):
            return pack(module.put_(unpack(a).clone(), i, unpack(v), accumulate=add))

        def oracle(a, i, v):
            return pack(torch.put(unpack(a), i, unpack(v), accumulate=add))

        def bwd(xs, ys, dy):
            a, i, v = xs
            g = unpack(dy[0])
            if generated:
                dx, ds = module.inplace_vjp(g, unpack(a), i, unpack(v), accumulate=add)
            else:
                from flag_gems.ops.put import put_backward

                if __package__:
                    from .compat import explicit_tuples
                else:
                    from compat import explicit_tuples
                hand = explicit_tuples(
                    put_backward,
                    "put_backward_kernel",
                    positional=("GRAD_SHAPE", "GRAD_STRIDES"),
                )
                dx, ds = hand(g, i, unpack(v).shape, add, (True, True))
            return pack(dx), pack(ds)

        return Case(
            dict(x=x, index=index, source=source),
            ("x", "source"),
            forward,
            oracle,
            bwd,
            generated_launches=2 if parts else 1,
            match_output_strides=not parts,
            capture_graph=not layout,
            kernel_scope=not layout,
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
    if op.startswith("index_fill"):
        mod = import_module("flag_gems.ops.index_fill")
        fn = mod.index_fill_vtc if generated else mod.index_fill
        shape = (11, 17, 67) if tail else (16, 128, 128)
        x = rand(*shape)
        strided = op == "index_fill_strided"
        if strided:
            x = x.transpose(0, 1)
        values = op in ("index_fill_value", "index_fill_both")
        args = {"x": x, "index": torch.tensor([0, 2, 3, 7])}
        if values:
            args["value"] = rand()
        active = (
            ("value",)
            if op == "index_fill_value"
            else ("x", "value") if values else ("x",)
        )
        return autograd_case(
            args,
            active,
            lambda x, i, v=0.25: fn(x, 1, i, v),
            lambda x, i, v=0.25: torch.index_fill(x, 1, i, v),
            match_output_strides=strided,
            handwritten_launches=1 if strided else 3 if values else 2,
            generated_launches=1 if strided or op == "index_fill_value" else 2,
            kernel_scope=not values,
        )
    if op.startswith("index_add"):
        mod = import_module("flag_gems.ops.index_add")
        unique = op == "index_add_unique"
        if unique:
            n, m, d, k = (4, 37, 513, 33) if tail else (8, 128, 512, 64)
        else:
            n, m, d, k = (5, 17, 73, 7) if tail else (16, 32, 128, 16)
        index = torch.randperm(m)[:k].clone()
        if not unique:
            index[-1] = index[0]
        args = {"x": rand(n, m, d), "index": index, "src": rand(n, k, d)}

        def oracle(x, idx, src):
            return torch.index_add(x, 1, idx, src)

        if op == "index_add":
            fn = mod.index_add_vtc if generated else mod.index_add
            return autograd_case(
                args, ("x", "src"), lambda x, i, s: fn(x, 1, i, s), oracle
            )

        def forward(x, idx, src):
            # The mutation is part of the original operator. Give both arms
            # a private destination and keep the supplied input immutable.
            return mod.index_add_(x.clone(), 1, idx, src)

        def backward(xs, ys, dy):
            _, i, s = xs
            if generated:
                return mod.index_add_inplace_vjp(dy[0], 1, i, s)
            from types import SimpleNamespace

            ctx = SimpleNamespace(dim=1, index=i, alpha=1)
            dx, _, _, ds, _ = mod.IndexAddOpFunction.backward(ctx, dy[0])
            return dx, ds

        return Case(
            args,
            ("x", "src"),
            forward,
            oracle,
            backward,
            replay_launches=int(unique),
            generated_launches=3 if op == "index_add_bfloat" else 1,
            capture_graph=not unique,
        )
    raise KeyError(op)
