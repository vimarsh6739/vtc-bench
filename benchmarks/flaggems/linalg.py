"""Householder and matrix-function comparisons."""

if __package__:
    from .contracts import Case, autograd_case
else:
    from contracts import Case, autograd_case


OPS = (
    "lu_lower",
    "lu_lower_double",
    "lu_upper",
    "lu_upper_double",
    "lu_unpack",
    "lu_unpack_double",
    "matrix_exp_product",
    "matrix_exp_sum",
    "matrix_exp_staged",
    "matrix_exp_product_double",
    "matrix_exp_sum_double",
    "matrix_exp_staged_double",
    "matrix_exp_scalar",
    "matrix_exp_scalar_double",
    "matrix_exp_small",
    "matrix_exp_small_double",
    "ormqr_replay",
    "ormqr_replay_double",
    "ormqr_left",
    "ormqr_left_double",
    "ormqr_right",
    "ormqr_right_double",
    "ormqr_tile_left",
    "ormqr_tile_right",
)


def _lu_unpack(op, config, rand, generated):
    import torch
    import triton
    import flag_gems as fg
    from flag_gems.ops.lu_unpack import lu_unpack_l_kernel, lu_unpack_u_kernel

    lower = op.startswith("lu_lower")
    joint = op.startswith("lu_unpack")
    m, n = (43, 29) if config == "tail" else (256, 128)
    if not lower:
        m, n = n, m
    k = min(m, n)
    x = rand(2, n, m).transpose(1, 2) if config == "tail" else rand(2, m, n)
    pivots = torch.arange(1, k + 1, dtype=torch.int32).repeat(2, 1)

    def reference(x, pivots):
        _, l, u = torch.lu_unpack(x, pivots, unpack_pivots=False)
        return (l, u) if joint else (l if lower else u)

    def forward(x, pivots):
        if joint:
            return fg.lu_unpack(x, pivots, unpack_pivots=False)[1:]
        rows, width = (m, k) if lower else (k, n)
        out = x.new_empty((2, rows, width))
        kernel = lu_unpack_l_kernel if lower else lu_unpack_u_kernel
        kernel[(2 * rows,)](
            x,
            out,
            m,
            n,
            k,
            *x.stride(),
            *out.stride(),
            min(1024, triton.next_power_of_2(width)),
        )
        return out

    def backward(xs, ys, dy):
        l, u = dy if joint else ((dy[0], None) if lower else (None, dy[0]))
        return fg.lu_unpack_backward(l, u, m, n)

    return Case(
        dict(lu=x, pivots=pivots),
        ("lu",),
        forward,
        reference,
        backward,
        differentiable=(0, 1) if joint else (0,),
        generated_launches=2 if joint else 1,
    )


def make(op, config, rand, generated):
    if op.startswith("lu_"):
        return _lu_unpack(op, config, rand, generated)
    if op.startswith("matrix_exp_"):
        return _matrix_exp(op, config, rand, generated)

    return _ormqr(op, config, rand, generated)


def _ormqr(op, config, rand, generated):
    import torch
    import flag_gems as fg
    from flag_gems.ops.ormqr import _reflect, ormqr_backward

    key = op.removeprefix("ormqr_").removesuffix("_double")
    left = not key.endswith("right")
    tiled = key.startswith("tile")
    rows, cols = (
        ((135, 9) if config == "tail" else (256, 16))
        if tiled
        else ((13, 7) if config == "tail" else (16, 8))
    )
    a, tau = torch.geqrf(rand(2, rows, 1))
    c = rand(2, rows, cols) if left else rand(2, cols, rows)
    inputs = dict(packed=a.contiguous(), tau=tau.contiguous(), other=c)

    def reference(a, tau, x):
        # Materialize the full reflector independently, including the
        # implicit one. The packed diagonal is not a vector entry.
        v = torch.cat((torch.ones_like(tau), a[:, 1:, 0]), 1)
        h = (
            torch.eye(rows, dtype=x.dtype)[None, :, :]
            - tau[:, :, None] * v[:, :, None] * v[:, None, :]
        )
        return h @ x if left else x @ h

    def forward(a, tau, x):
        if key != "replay":
            return fg.ormqr(a, tau, x, left=left, transpose=False)
        import triton

        y = torch.empty_like(x)
        args = (
            rows,
            cols,
            0,
            tuple(a.stride()),
            tuple(tau.stride()),
            tuple(x.stride()),
            tuple(y.stride()),
        )
        tile = (triton.next_power_of_2(rows), triton.next_power_of_2(cols))
        if generated:
            _reflect[(2,)](
                a, tau, x, y, *args, (2,), *tile, num_warps=8, enable_fp_fusion=False
            )
        else:
            _reflect[(2,)](
                a,
                tau,
                x,
                y,
                None,
                None,
                None,
                None,
                *args,
                tuple(x.stride()),
                tuple(a.stride()),
                tuple(tau.stride()),
                tuple(x.stride()),
                (2,),
                False,
                *tile,
                num_warps=8,
                enable_fp_fusion=False,
            )
        return y

    zero = "zero_gradient_kernel_rank_1"
    copy = "_copy_value_kernel_rank_1"
    options = dict(
        preprocess=(zero, zero, copy, zero if key == "replay" else copy),
        reference_preprocess=(zero,),
    )
    if key == "replay":

        def backward(xs, ys, dy):
            return ormqr_backward(*xs, dy[0], left, False)

        return Case(inputs, tuple(inputs), forward, reference, backward, **options)
    return autograd_case(inputs, tuple(inputs), forward, reference, **options)


def _matrix_exp(op, config, rand, generated):
    import torch
    import flag_gems as fg

    key = op.removeprefix("matrix_exp_").removesuffix("_double")
    if key in ("product", "sum"):
        return _matrix_stage(key, config, rand, generated)
    if key == "staged":
        n = 17 if config == "tail" else 32
        x = rand(2, n, n) * (0.05 / n)
        x[0].zero_()
        # One batch member takes the identity branch in squaring.
        # Keep the other strictly between theta and 2 theta.
        x[1].diagonal().add_(1.5 if x.dtype == torch.float64 else 3.5)
        return autograd_case(
            dict(x=x),
            ("x",),
            fg.linalg_matrix_exp,
            torch.linalg.matrix_exp,
            handwritten_launches=11,
            generated_launches=8,
            replay_launches=9,
            cotangent_scale=0.01,
            capture_graph=False,
            kernel_scope=False,
        )

    n = 1 if key == "scalar" else (5 if config == "tail" else 8)
    x = rand(3 if config == "tail" else 8, n, n) / (n**0.5)
    x[0].zero_()
    x[1].mul_(1.5)
    return autograd_case(
        dict(x=x),
        ("x",),
        fg.linalg_matrix_exp,
        torch.linalg.matrix_exp,
        handwritten_launches=3,
    )


def _matrix_stage(key, config, rand, generated):
    import torch
    from importlib import import_module

    m = import_module("flag_gems.ops.linalg_matrix_exp")
    n = 17 if config == "tail" else 64
    inputs = dict(a=rand(2, n, n), b=rand(2, n, n))
    if key == "product":
        oracle = torch.bmm
    else:
        oracle = torch.add

    if generated:

        def forward(a, b):
            if key == "product":
                return m._product(
                    a, b, torch.zeros(2, dtype=torch.int32, device=a.device)
                )
            return m._sum_terms(a, b)

        return autograd_case(inputs, tuple(inputs), forward, oracle)

    from flag_gems.ops.bmm import matrix_gradients, matrix_plan
    from flag_gems.ops.add import add_backward

    def forward(a, b):
        block = 32 if a.dtype == torch.float64 or n <= 32 else 64
        grid = (len(a) * (n // block + int(n % block != 0)) ** 2,)
        meta = dict(BLOCK_M=block, BLOCK_N=block, num_warps=4)
        y = torch.empty_like(a)
        if key == "product":
            s = torch.zeros(2, dtype=torch.int32, device=a.device)
            m._matrix_exp_bmm_kernel[grid](
                a,
                b,
                a,
                y,
                s,
                n,
                SCALE_A=False,
                SCALE_B=False,
                HAS_ACC=False,
                BLOCK_K=block,
                **meta,
            )
        else:
            m._matrix_exp_add_kernel[grid](a, b, y, n, **meta)
        return y

    def backward(xs, ys, dy):
        if key == "product":
            return matrix_gradients(matrix_plan(*xs, (True, True)), *xs, dy[0])[:2]
        return add_backward(dy[0])

    return Case(inputs, tuple(inputs), forward, oracle, backward)
