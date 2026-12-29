"""Sparse kernels compared on their value buffers with fixed coordinates."""

if __package__:
    from .contracts import Case, autograd_case
else:
    from contracts import Case, autograd_case


OPS = (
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
