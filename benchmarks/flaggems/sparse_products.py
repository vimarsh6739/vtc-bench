"""CSR matrix kernels on fixed patterns. Exclude container construction."""

if __package__:
    from .contracts import Case
else:
    from contracts import Case

OPS = (
    "csr_sum",
    "csr_sum_values",
    "csr_sum_weight",
    "csr_mean",
    "csr_mean_values",
    "csr_mean_weight",
    "csr_amax",
    "csr_amin",
    "csr_amax_values",
    "csr_amin_weight",
    "csr_mean_double",
    "csr_amax_double",
)


def make(op, config, rand, generated):
    from importlib import import_module
    import torch
    import triton

    m = import_module("flag_gems.ops._sparse_mm_reduce_impl")
    b = import_module("flag_gems.ops._sparse_mm_reduce_impl_backward")
    kind = op.split("_")[1]
    route = kind in ("amax", "amin")
    needs = (not op.endswith("_weight"), not op.endswith("_values"))
    active = tuple(name for name, use in zip(("values", "weight"), needs) if use)
    lengths = (
        (0, 2, 1, 13, 3, 1, 5, 8, 6, 1, 3, 9, 7, 2, 0, 11, 1)
        if config == "tail"
        else (8,) * 32
    )
    rows = len(lengths)
    k, n = (23, 269) if config == "tail" else (32, 256)
    crow = torch.tensor([0, *lengths]).cumsum(0)
    cols = [
        sorted((i + 5 * j) % k for j in range(count)) for i, count in enumerate(lengths)
    ]
    col = torch.tensor([j for indices in cols for j in indices])
    nnz = col.numel()
    values = rand(nnz)
    weight = rand(k, n)
    if route:
        # Make ties exact in both precisions. The caller supplies the
        # first stored entry that wins, with nnz for an empty row.
        values = values.mul(16).round() / 16
        weight = weight.mul(16).round() / 16
        start = int(crow[1])
        values[start : start + 2] = 1.0
        weight[col[start + 1], :11] = weight[col[start], :11]

    def fold(values, weight, crow, col):
        result = []
        winners = []
        for i, j in zip(crow[:-1].tolist(), crow[1:].tolist()):
            terms = values[i:j, None] * weight[col[i:j]]
            idx = torch.full((n,), nnz, dtype=torch.long)
            if i == j or kind == "sum":
                y = terms.sum(0)
            elif kind == "mean":
                y = terms.mean(0)
            else:
                y, slot = terms.max(0) if kind == "amax" else terms.min(0)
                idx = slot + i
            result.append(y)
            winners.append(idx)
        return torch.stack(result), torch.stack(winners)

    indices = (
        fold(values.double(), weight.double(), crow, col)[1]
        if route
        else torch.empty(0, dtype=torch.long)
    )
    f64 = values.dtype == torch.float64

    def forward(values, weight, crow, col, indices):
        out = values.new_empty((rows, n))
        block = min(triton.next_power_of_2(n), 256)
        m._sparse_mm_reduce_impl_kernel[(rows, triton.cdiv(n, block))](
            crow,
            col,
            values,
            weight,
            out,
            rows,
            n,
            *weight.stride(),
            *out.stride(),
            IS_FP64=f64,
            REDUCE=m._REDUCE_CODES[kind],
            BLOCK_N=block,
            num_warps=4,
        )
        return out

    def ref(values, weight, crow, col, indices):
        y, expected = fold(values, weight, crow, col)
        if route and not torch.equal(indices, expected):
            raise AssertionError("Wrong first-index CSR selection")
        return y

    def backward(xs, ys, dy):
        values, weight, crow, col, indices = xs
        g = dy[0]
        if generated:
            dv, dw = b._csr_vjp(
                crow, col, values, weight, g, kind, indices if route else None, needs
            )
        else:
            dv = torch.zeros_like(values) if needs[0] else None
            dw = torch.zeros_like(weight) if needs[1] else None
            block = min(triton.next_power_of_2(n), 1024)
            grid = (nnz, triton.cdiv(n, block))
            opts = dict(IS_FP64=f64, BLOCK_N=block, num_warps=4)
            if route:
                b._sparse_mm_reduce_impl_bwd_amax_kernel[(rows, grid[1])](
                    indices,
                    *indices.stride(),
                    col,
                    values,
                    weight,
                    g,
                    dv if needs[0] else g,
                    dw if needs[1] else weight,
                    n,
                    nnz,
                    *weight.stride(),
                    *g.stride(),
                    *weight.stride(),
                    HAS_VAL=needs[0],
                    HAS_OTHER=needs[1],
                    **opts,
                )
            else:
                if needs[0]:
                    b._sparse_mm_reduce_impl_bwd_val_kernel[grid](
                        crow,
                        col,
                        weight,
                        g,
                        dv,
                        n,
                        rows,
                        *weight.stride(),
                        *g.stride(),
                        IS_MEAN=kind == "mean",
                        **opts,
                    )
                if needs[1]:
                    if kind == "mean":
                        fn = b._sparse_mm_reduce_impl_bwd_other_mean_kernel
                    else:
                        fn = b._sparse_mm_reduce_impl_bwd_other_kernel
                        opts["IS_MEAN"] = False
                    fn[grid](
                        crow,
                        col,
                        values,
                        g,
                        dw,
                        n,
                        rows,
                        *g.stride(),
                        *dw.stride(),
                        **opts,
                    )
        return tuple(x for x in (dv, dw) if x is not None)

    return Case(
        dict(values=values, weight=weight, crow=crow, col=col, indices=indices),
        active,
        forward,
        ref,
        backward,
        handwritten_launches=1 if route else sum(needs),
    )
