"""Compare reductions over the active floating-point COO value buffers."""

if __package__:
    from .contracts import Case
else:
    from contracts import Case

OPS = (
    "sparse_sum_rows",
    "sparse_sum_rows_double",
    "sparse_sum_dense",
    "sparse_sum_dense_double",
    "sparse_sum_full",
    "sparse_sum_full_double",
    "sparse_sum_project",
    "sparse_sum_project_double",
)


def make(op, config, rand, generated):
    from importlib import import_module
    import torch
    import triton

    m = import_module("flag_gems.ops._sparse_sum")
    b = import_module("flag_gems.ops._sparse_sum_backward")
    tail = config == "tail"
    which = op.removeprefix("sparse_sum_").removesuffix("_double")
    n = 131 if tail else 512
    cols = 267 if tail else 512
    block = b._BLOCK

    def broadcast(seed, x, row_width, retained, same=False, general=None):
        out = torch.empty_like(x)
        kd, sizes, strides, grad = (0, (), (), ()) if general is None else general
        b._ssb_copy[(triton.cdiv(x.numel(), block),)](
            seed,
            out,
            x.numel(),
            retained if same else 0,
            R_OUT=row_width,
            SAME_ROW=same,
            IDENTITY=False,
            DENSE_MODE=b._DM_SUFFIX if not kd else b._DM_GENERAL,
            D_KEEP_RUN=1 if kd else retained,
            KD_POS=kd,
            KD_SIZES=sizes,
            KD_STRIDES=strides,
            G_STRIDES=grad,
            BLOCK=block,
            num_warps=b._WARPS,
        )
        return out

    if which == "rows":

        def forward(x):
            return m._reduce_entry_axis(x, tuple(x.shape[1:]))

        def backward(xs, ys, dy):
            x = xs[0]
            if generated:
                return (m._row_vjp(dy[0], x.shape, x.dtype),)
            return (broadcast(dy[0], x, cols, cols),)

        return Case(
            dict(x=rand(n, cols)), ("x",), forward, lambda x: x.sum(0), backward
        )
    if which == "full":

        def forward(x):
            return m._reduce_values(x, None)

        def backward(xs, ys, dy):
            x = xs[0]
            if generated:
                return (m._total_vjp(dy[0], x.shape, x.dtype),)
            return (broadcast(dy[0], x, 1, 1),)

        return Case(
            dict(x=rand(4619 if tail else 16384)),
            ("x",),
            forward,
            lambda x: x.sum(),
            backward,
            generated_launches=2,
        )
    if which == "dense":
        p, q, r = (3, 17, 7) if tail else (4, 32, 8)
        x = rand(n, p, q, r)
        table = torch.tensor([r, 0, 1, p, q, r, q * r, r, 1])

        def forward(x, table):
            out = x.new_zeros(n, p, r)
            m._ssum_dense_sum[(n,)](
                x,
                out,
                p * q * r,
                p * r,
                table,
                table[3:6],
                table[6:],
                DENSE_DIM=3,
                KEEP_MASK=5,
                BLOCK=256,
            )
            return out

        def backward(xs, ys, dy):
            x, table = xs
            if generated:
                return (
                    m._dense_vjp(dy[0], x.shape, x.dtype, [0, 2], layout=(5, table)),
                )
            return (
                broadcast(
                    dy[0], x, p * q * r, p * r, True, (2, (p, r), (q * r, 1), (r, 1))
                ),
            )

        return Case(
            dict(x=x, table=table), ("x",), forward, lambda x, table: x.sum(2), backward
        )
    if which != "project":
        raise ValueError(op)
    # One compaction block. Its exclusive base is always zero. The output
    # support is known before launch, including gaps and repeated destinations.
    rows, width, key_space = (23, 3, 151) if tail else (32, 4, 256)
    coords = torch.arange(0, key_space, 2 if tail else 1)
    idx = torch.cartesian_prod(torch.arange(rows), coords).T.contiguous()
    n = idx.shape[1]
    positions = torch.full((key_space,), -1)
    positions[coords] = torch.arange(len(coords))
    x = rand(n, width)
    opts = dict(DENSE_NUM=width, KEEP_MASK=2, SPARSE_DIM=2, BLOCK=1024)

    def projection(x, idx, table, positions):
        acc = x.new_zeros(key_space, width)
        flag = idx.new_zeros(key_space, dtype=torch.int32)
        out_idx = idx.new_empty(1, len(coords))
        out = x.new_empty(len(coords), width)
        base = flag.new_zeros(1)
        m._ssum_scatter[(triton.cdiv(n, 1024),)](idx, x, acc, flag, n, table, **opts)
        m._ssum_emit[(1,)](
            flag, acc, out_idx, out, base, key_space, len(coords), table, **opts
        )
        return out, out_idx

    def ref(x, idx, table, positions):
        coo = torch.sparse_coo_tensor(
            idx, x, (rows, key_space, width), is_coalesced=True
        )
        return coo.to_dense().sum(0)[coords], coords[None]

    def project_grad(xs, ys, dy):
        x, idx, table, positions = xs
        if generated:
            shadow = m._emit_vjp(dy[0], positions, x.dtype)
            return (m._scatter_vjp(idx, shadow, table, 2, x.dtype),)
        out = torch.empty_like(x)
        b._ssb_gather[(triton.cdiv(x.numel(), block),)](
            dy[0],
            idx,
            positions,
            out,
            x.numel(),
            width,
            *idx.stride(),
            R_OUT=width,
            NKS=1,
            KS=(1,),
            KEY_STRIDES=(1,),
            DENSE_MODE=b._DM_SUFFIX,
            D_KEEP_RUN=width,
            KD_POS=0,
            KD_SIZES=(),
            KD_STRIDES=(),
            G_STRIDES=(),
            BLOCK=block,
            num_warps=b._WARPS,
        )
        return (out,)

    return Case(
        dict(x=x, idx=idx, table=torch.tensor([0, 1]), positions=positions),
        ("x",),
        projection,
        ref,
        project_grad,
        generated_launches=2,
    )
