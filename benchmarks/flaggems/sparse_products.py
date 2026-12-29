"""CSR matrix kernels on fixed patterns. Exclude container construction."""

if __package__:
    from .contracts import Case
else:
    from contracts import Case

OPS = (
    "sampled_addmm_bias",
    "sampled_addmm_left",
    "sampled_addmm_right",
    "sampled_addmm_joint",
    "sampled_addmm_bias_double",
    "sampled_addmm_joint_double",
    "sparse_addmm_full",
    "sparse_addmm_vector",
    "sparse_addmm_scalar",
    "sparse_addmm_row",
    "sparse_addmm_col",
    "sparse_addmm_weight_csc",
    "sparse_addmm_weight",
    "sparse_addmm_values",
    "sparse_addmm_joint",
    "sparse_addmm_values_csc",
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

    if op.startswith("sampled_addmm_"):
        return _sampled_case(op, config, rand, generated)

    if op.startswith("sparse_addmm_"):
        return _addmm_case(op, config, rand, generated)

    m = import_module("flag_gems.ops._sparse_mm_reduce_impl")
    b = import_module("flag_gems.ops._sparse_mm_reduce_impl_backward")
    kind = op.split("_")[1]
    route = kind in ("amax", "amin")
    needs = (not op.endswith("_weight"), not op.endswith("_values"))
    active = tuple(name for name, use in zip(("values", "weight"), needs) if use)
    rows, k, n, crow, col = _pattern(config)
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


def _pattern(config):
    import torch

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
    return rows, k, n, crow, col


def _addmm_case(op, config, rand, generated):
    from importlib import import_module
    import torch
    import triton

    m = import_module("flag_gems.ops._sparse_addmm")
    b = import_module("flag_gems.ops._sparse_addmm_backward")
    variant = op.removeprefix("sparse_addmm_").removesuffix("_double")
    rows, k, n, crow, col = _pattern(config)
    shapes = dict(full=(rows, n), vector=(n,), scalar=(), row=(1, n), col=(rows, 1))
    bias = rand(*shapes.get(variant, (n,)))
    values = rand(col.numel())
    weight = rand(k, n)
    beta, alpha = -0.75, 1.25
    needs = (
        variant in shapes or variant == "joint",
        variant in ("values", "values_csc", "joint"),
        variant in ("weight", "weight_csc", "joint"),
    )
    active = tuple(
        name for name, use in zip(("bias", "values", "weight"), needs) if use
    )
    layouts = {}
    csc = variant == "values_csc"
    row = torch.repeat_interleave(torch.arange(rows), crow.diff())
    # Input values are in the caller's native CSC order for this case.
    permutation = (
        torch.argsort(torch.argsort(col * rows + row))
        if csc
        else torch.arange(col.numel())
    )

    def forward(bias, values, weight, crow, col, permutation):
        # The primal always traverses CSR. The library also accepts CSC
        # and can directly traverse that structure in its weight gradient.
        if csc:
            values = values[permutation]
        matrix = torch.sparse_csr_tensor(crow, col, values, size=(rows, k))
        layouts["csr"] = matrix
        if variant == "weight_csc" or csc:
            layouts["csc"] = matrix.to_sparse_csc()
        out = weight.new_empty((rows, n))
        block = min(triton.next_power_of_2(n), 256)
        m._sparse_addmm_kernel[(rows, triton.cdiv(n, block))](
            crow,
            col,
            values,
            weight,
            bias,
            out,
            alpha,
            beta,
            rows,
            n,
            *weight.stride(),
            *m._bias_strides(bias, rows, n),
            *out.stride(),
            HAS_SPARSE=True,
            HAS_BIAS=True,
            IS_FP64=weight.dtype == torch.float64,
            BLOCK_N=block,
            num_warps=4,
        )
        return out

    def reference(bias, values, weight, crow, col, permutation):
        values = values[permutation]
        matrix = values.new_zeros((rows, k)).index_put((row, col), values)
        return torch.addmm(bias, matrix, weight, beta=beta, alpha=alpha)

    def backward(xs, ys, dy):
        bias, values, weight, crow, col, permutation = xs
        g = dy[0]
        if generated:
            if csc:
                values = layouts["csr"].values()
            grads = b._addmm_vjp(g, bias, crow, col, values, weight, beta, alpha, needs)
            if csc:
                return (
                    b._restore_values(
                        layouts["csc"], layouts["csr"], grads[1]
                    ).values(),
                )
        elif csc:
            return (b._sample_csc(layouts["csc"], b._dense_matmul(g, weight.T), alpha),)
        else:
            matrix = layouts["csc" if variant == "weight_csc" else "csr"]
            db = b._bias_grad(bias, g, beta) if needs[0] else None
            dv = (
                b._sample_csr(matrix, b._dense_matmul(g, weight.T), alpha)
                if needs[1]
                else None
            )
            dw = b._dense_grad_mat2(matrix, g, alpha) if needs[2] else None
            grads = (db, dv, dw)
        return tuple(t for t in grads if t is not None)

    count = needs[0] + 2 * needs[1] + (1 if variant == "weight_csc" else 4) * needs[2]
    return Case(
        dict(
            bias=bias,
            values=values,
            weight=weight,
            crow=crow,
            col=col,
            permutation=permutation,
        ),
        active,
        forward,
        reference,
        backward,
        handwritten_launches=count,
        postprocess=("_csr_values_in_csc_order",) if csc else (),
    )


def _sampled_case(op, config, rand, generated):
    from importlib import import_module
    import torch

    m = import_module("flag_gems.ops.sparse_sampled_addmm")
    variant = op.removeprefix("sampled_addmm_").removesuffix("_double")
    names = ("bias", "left", "right")
    active = names if variant == "joint" else (variant,)
    needs = tuple(name in active for name in names)
    batches, rows, k, cols = (2, 19, 39, 35) if config == "tail" else (2, 64, 64, 64)
    mask = (torch.arange(rows)[:, None] * 3 + torch.arange(cols)[None, :]) % 4 == 1
    # Keep one structurally present zero. The additive point is sparse,
    # but ATen allows a dense gradient at every additive coordinate.
    mask = mask.expand(batches, -1, -1).contiguous()
    bias = rand(batches, rows, cols) * mask
    bias[:, 0, 1] = 0.0
    left = rand(batches, rows, k)
    right = rand(batches, k, cols)
    pattern = mask.to(torch.float32).to_sparse_csr()
    crow, col = pattern.crow_indices(), pattern.col_indices()
    ctx = {}
    beta, alpha = -0.75, 1.25

    def forward(bias, left, right, crow, col):
        row = torch.repeat_interleave(
            torch.arange(rows, device=col.device),
            crow[0].diff(),
            output_size=col.shape[1],
        )
        values = bias[:, row, col[0]]
        x = torch.sparse_csr_tensor(crow, col, values, size=bias.shape)
        args = (x, left, right)
        leaves = [arg.requires_grad_() for arg, use in zip(args, needs) if use]
        out = m.sparse_sampled_addmm(*args, beta=beta, alpha=alpha)
        ctx.update(out=out, leaves=leaves)
        return m._grad_to_dense(out.detach())

    def reference(bias, left, right, crow, col):
        return beta * bias + alpha * (left @ right) * mask

    def backward(xs, ys, dy):
        return torch.autograd.grad(ctx["out"], ctx["leaves"], dy[0], retain_graph=True)

    product = any(needs[1:])
    return Case(
        dict(bias=bias, left=left, right=right, crow=crow, col=col),
        active,
        forward,
        reference,
        backward,
        handwritten_launches=sum(needs) + 2 * product,
        preprocess=("_csr_value_index_kernel",) if product else (),
    )
