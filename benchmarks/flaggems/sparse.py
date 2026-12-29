"""Sparse kernels compared on their value buffers with fixed coordinates."""

if __package__:
    from .contracts import Case, autograd_case
else:
    from contracts import Case, autograd_case


OPS = (
    "sparse_log_wide",
    "sparse_log_wide_double",
    "sparse_log_wide_outer",
    "sparse_log_dense",
    "sparse_log_dense_double",
    "sparse_log_ordered",
    "sparse_log_pool",
    "sparse_log_pool_double",
    "sparse_log_pool_rank9",
    "sparse_softmax_singletons",
    "sparse_softmax_scatter",
    "sparse_softmax_payload",
    "sparse_softmax_payload_double",
    "sparse_softmax_runs",
    "sparse_softmax_dense",
    "sparse_softmax_dense_double",
    "sparse_mask",
    "sparse_mask_payload",
    "sparse_lookup",
)


def make(op, config, rand, generated):
    from importlib import import_module
    import torch
    import triton

    if op.startswith("sparse_log_"):
        return _log_softmax_case(op, config, rand, generated)

    if op in ("sparse_softmax_dense", "sparse_softmax_dense_double"):
        m = import_module("flag_gems.ops._sparse_softmax")
        shape = (2, 37, 7) if config == "tail" else (4, 256, 8)
        values = rand(31, *shape)

        def forward(values):
            cfg = m._plan((31,) + shape, 1, 2, shape, 31, values, values.dtype, True)
            return m._SparseSoftmax.apply(values, cfg)

        return autograd_case(
            dict(values=values),
            ("values",),
            forward,
            lambda values: values.softmax(2),
            handwritten_launches=2,
        )

    if op == "sparse_softmax_runs":
        m = import_module("flag_gems.ops._sparse_softmax")
        lengths = (3, 1, 117, 2, 1, 11, 13, 5) if config == "tail" else (32,) * 32
        n = sum(lengths)
        ids = torch.repeat_interleave(torch.arange(len(lengths)), torch.tensor(lengths))

        def plan(ids):
            return dict(
                gid=ids,
                slot=ids,
                G=len(lengths),
                nnz=n,
                stride_r=1,
                m=1,
                B_D=1,
                acc64=False,
                group_bw=True,
                run_bound=max(lengths),
            )

        def forward(values, ids):
            out = torch.empty_like(values)
            m._sparse_contig_kernel[(n,)](
                ids, values, out, n, 1, 1, B_R=64, B_D=1, ACC64=False
            )
            return out

        def ref(values, ids):
            return torch.cat([x.softmax(0) for x in values.split(lengths)])

        def backward(xs, ys, dy):
            values, ids = xs
            dx = torch.zeros_like(values)
            if generated:
                m._run_backward(plan(ids), dy[0], ys[0], dx, values)
            else:
                m._case_a_backward(plan(ids), dy[0], ys[0], dx)
            return (dx,)

        return Case(
            dict(values=rand(n), ids=ids),
            ("values",),
            forward,
            ref,
            backward,
            handwritten_launches=2,
        )

    if op == "sparse_softmax_singletons":
        m = import_module("flag_gems.ops._sparse_softmax")
        n = 1037 if config == "tail" else 4096

        def forward(values, ids):
            out = torch.empty_like(values)
            m._ones_kernel[(triton.cdiv(n, 1024),)](values, out, n, BLOCK=1024)
            return out

        def ref(values, ids):
            return values[:, None].softmax(1).flatten()

        def backward(xs, ys, dy):
            values, ids = xs
            dx = torch.zeros_like(values)
            if generated:
                m._singleton_backward(dy[0], ys[0], dx, values)
            else:
                cfg = dict(slot=ids, G=n, nnz=n, m=1, acc64=False, group_bw=True)
                m._case_a_backward(cfg, dy[0], ys[0], dx)
            return (dx,)

        return Case(
            dict(values=rand(n), ids=torch.arange(n)),
            ("values",),
            forward,
            ref,
            backward,
            handwritten_launches=2,
        )
    if op in (
        "sparse_softmax_scatter",
        "sparse_softmax_payload",
        "sparse_softmax_payload_double",
    ):
        m = import_module("flag_gems.ops._sparse_softmax")
        single = op == "sparse_softmax_scatter"
        rows, cols = (151, 7) if config == "tail" else (32, 64)
        dense = () if single else ((3, 2) if config == "tail" else (8,))
        n = rows * cols
        values = rand(n, *dense)
        width = values.numel() // n
        slots = torch.arange(values.numel()) % (cols * width)
        total = values.numel()
        grid = (triton.cdiv(total, 1024),)
        acc64 = values.dtype == torch.float64
        opts = dict(ACC64=acc64, BLOCK=1024)
        maximum = m._scatter_max1_kernel if single else m._scatter_max_kernel
        exp = m._scatter_sum1_kernel if single else m._scatter_sum_kernel
        norm = m._normalize1_kernel if single else m._normalize_kernel

        def forward(values, slots):
            mx = values.new_full((cols * width,), float("-inf"))
            sums = torch.zeros_like(mx)
            out = torch.empty_like(values)
            maximum[grid](slots, values, mx, total, **opts)
            exp[grid](slots, values, mx, sums, out, total, **opts)
            norm[grid](slots, sums, out, total, **opts)
            return out

        def ref(values, slots):
            return values.view(rows, cols, *dense).softmax(0).reshape_as(values)

        def backward(xs, ys, dy):
            values, slots = xs
            cfg = dict(
                slot=slots, G=cols * width, nnz=n, m=width, acc64=acc64, group_bw=True
            )
            dx = torch.zeros_like(values)
            if generated:
                m._scatter_backward(cfg, dy[0], dx, values)
            else:
                m._case_a_backward(cfg, dy[0], ys[0], dx)
            return (dx,)

        return Case(
            dict(values=values, slots=slots),
            ("values",),
            forward,
            ref,
            backward,
            handwritten_launches=2,
            generated_launches=2,
            replay_launches=2,
        )

    m = import_module("flag_gems.ops.sparse_mask")
    n = 263 if config == "tail" else 1024
    width = 13 if config == "tail" else 128
    rows, cols = 17, 53
    ids = (torch.arange(n) * 79 + 5) % (rows * cols)
    ids[7:12] = ids[:5]
    idx = torch.stack((ids // cols, ids % cols))
    if op in ("sparse_mask", "sparse_mask_payload"):
        dense = () if op == "sparse_mask" else (width,)

        def gather(x, idx):
            return m._SparseMaskGather.apply(
                x, idx, tuple(x.shape), 2, len(dense), dense
            )

        return autograd_case(
            dict(x=rand(rows, cols, *dense), idx=idx),
            ("x",),
            gather,
            lambda x, idx: x[tuple(idx)],
        )
    # Isolate the actual lookup. Avoid charging coalescing and key
    # construction to either arm. The auxiliary hit vector is exact.
    keys = torch.arange(1, rows * cols, 2)
    values = rand(len(keys), width)
    opts = dict(BLOCK_I=m._BLOCK_I, BLOCK_D=m._BLOCK_D, num_warps=m._NUM_WARPS)
    grid = (triton.cdiv(n, m._BLOCK_I),)

    def lookup(values, idx, keys):
        out = values.new_zeros(n, width)
        hit = idx.new_full((n,), -1)
        m._sparse_lookup_gather_kernel[grid](
            keys,
            values,
            idx,
            out,
            hit,
            len(keys),
            n,
            width,
            *m._axis_args([cols, 1]),
            P=2,
            STEPS=(len(keys) - 1).bit_length() + 1,
            **opts,
        )
        return out, hit

    def reference(values, idx, keys):
        positions = torch.full((rows * cols,), -1, dtype=torch.long)
        positions[keys] = torch.arange(len(keys))
        hit = positions[idx[0] * cols + idx[1]]
        result = torch.where((hit >= 0)[:, None], values[hit.clamp_min(0)], 0.0)
        return result, hit

    def reverse(xs, ys, dy):
        values, idx, keys = xs
        if generated:
            return (m._lookup_vjp(dy[0], ys[1], keys, idx),)
        dv = torch.zeros_like(values)
        m._sparse_lookup_scatter_kernel[grid](ys[1], dy[0], dv, n, width, **opts)
        return (dv,)

    return Case(
        dict(values=values, idx=idx, keys=keys), ("values",), lookup, reference, reverse
    )


def _log_softmax_case(op, config, rand, generated):
    """Isolate values after the join. All seeds are already on the output support."""
    from importlib import import_module
    import torch
    import triton

    m = import_module("flag_gems.ops._sparse_log_softmax")
    tail = config == "tail"
    which = op.removeprefix("sparse_log_").removesuffix("_double")
    if which.startswith("pool"):
        rank = 9 if which == "pool_rank9" else 2
        lengths = (3, 1, 13, 5, 11, 2, 17, 7) if tail else (16,) * 16
        width = 69 if tail else 64
        n = sum(lengths)
        start = torch.tensor([0, *lengths]).cumsum(0)
        # Sorting coalesced (row, column) pairs by the kept column
        # gives this permutation into consecutive normalization groups.
        coords = [
            (i, j) for i in range(max(lengths)) for j, L in enumerate(lengths) if i < L
        ]
        order = torch.tensor(sorted(range(n), key=lambda i: coords[i][1]))
        values = rand(n, width)
        f64 = values.dtype == torch.float64
        size = (max(lengths), len(lengths)) + (1,) * (rank - 2) + (width,)
        block = m._BLOCK_D
        grid = (len(lengths), triton.cdiv(width, block))

        def grouped(values, start, order):
            out = torch.empty_like(values)
            m._group_lse[grid](
                values, out, start, order, width, f64, False, BLOCK_D=block
            )
            return out

        def reference(values, start, order):
            rows = [x.log_softmax(0) for x in values[order].split(lengths)]
            return torch.cat(rows)[order.argsort()]

        def group_grad(xs, ys, dy):
            values, start, order = xs
            if generated:
                return (
                    m._value_vjp(ys[0], dy[0], 0, rank, size, (width,), (start, order)),
                )
            dx = torch.empty_like(values)
            acc = values.new_empty(len(lengths) * width)
            if rank == 9:
                m._bwd_gseq[grid](dy[0], start, order, acc, width, f64, BLOCK_D=block)
                m._bwd_gwrite[grid](
                    dy[0], ys[0], start, order, acc, dx, width, f64, BLOCK_D=block
                )
            else:
                m._bwd_fast_gseq[grid](
                    dy[0],
                    start,
                    order,
                    acc,
                    width,
                    ROWS=1,
                    F64=f64,
                    BLOCK_ROWS=1,
                    BLOCK_D=block,
                )
                m._bwd_fast_gwrite[grid](
                    dy[0], ys[0], start, order, acc, dx, width, F64=f64, BLOCK_D=block
                )
            return (dx,)

        return Case(
            dict(values=values, start=start, order=order),
            ("values",),
            grouped,
            reference,
            group_grad,
            handwritten_launches=2,
        )

    outer = 1 if which == "wide" else (3 if tail else 4)
    inner = 1 if which.startswith("wide") else (7 if tail else 8)
    red = (53 if tail else 256) if inner == 1 else (31 if tail else 64)
    if which == "ordered":
        red = 137 if tail else 256
    oi = outer * inner
    n = 19 if tail else 32
    rank = 9 if which == "ordered" else 1
    dense = (outer, red, inner)
    size = (n,) + (1,) * (rank - 1) + dense
    values = rand(n, outer * red * inner)
    f64 = values.dtype == torch.float64
    n2 = triton.next_power_of_2(red)

    def forward(values):
        out = torch.empty_like(values)
        if inner == 1:
            m._lse_wide[(n, outer)](values, out, red, n2, outer, f64, False)
        else:
            block = 32 if red > 64 else 64 if red > 32 else m._BLOCK_CI
            m._lse_dense[(n, triton.cdiv(oi, block))](
                values,
                out,
                red,
                inner,
                oi,
                f64,
                False,
                NP2R=n2,
                SMALL=red <= 128,
                BLOCK_CI=block,
            )
        return out

    def ref(values):
        return values.reshape(n, *dense).log_softmax(2).reshape_as(values)

    def backward(xs, ys, dy):
        if generated:
            return (m._value_vjp(ys[0], dy[0], rank + 1, rank, size, dense, None),)
        dx = torch.empty_like(ys[0])
        if rank == 9:
            m._bwd_dense[(n, triton.cdiv(oi, m._BLOCK_CI))](
                dy[0], ys[0], dx, red, inner, oi, f64, BLOCK_CI=m._BLOCK_CI
            )
        elif oi == 1:
            m._bwd_contiguous_long[(n,)](dy[0], ys[0], dx, red, BLOCK=n2)
        else:
            block = min(m._BLOCK_CI, triton.next_power_of_2(oi))
            rows = triton.next_power_of_2(min(m._BLOCK_CI // block, n))
            m._bwd_fast_dense[(triton.cdiv(n, rows), triton.cdiv(oi, block))](
                dy[0],
                ys[0],
                dx,
                red,
                inner,
                oi,
                n,
                F64=f64,
                BLOCK_ROWS=rows,
                BLOCK_CI=block,
                CHUNK=8,
            )
        return (dx,)

    return Case(dict(values=values), ("values",), forward, ref, backward)
