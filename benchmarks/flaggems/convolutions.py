"""Convolution primals with individual and joint activities."""

if __package__:
    from .contracts import Case, autograd_case
else:
    from contracts import Case, autograd_case

OPS = (
    "conv_tbc_boundary",
    "conv_tbc_boundary_bias",
    "conv_tbc_interior",
    "conv_tbc_interior_bias",
    "conv_tbc_joint",
    "cudnn_residual_epilogue",
    "cudnn_residual_chain",
    "cudnn_conv_filter",
    "cudnn_conv_joint",
    "cudnn_relu_epilogue",
    "cudnn_relu_chain",
    "cudnn_relu_line_input",
    "cudnn_relu_line_joint",
    "cudnn_relu_image_input",
    "cudnn_relu_image_joint",
    "cudnn_relu_volume_input",
    "cudnn_relu_volume_joint",
    "thnn_dot_input",
    "thnn_dot_weight",
    "thnn_dot_bias",
    "thnn_dot_joint",
    "thnn_fma_input_double",
    "thnn_fma_weight_double",
    "thnn_fma_bias_double",
    "thnn_fma_joint_double",
    "transpose2d_scalar",
    "transpose2d_pointwise",
    "transpose2d_stride2",
    "transpose2d_direct",
    "transpose2d_residue",
    "transpose2d_static",
    "transpose2d_scatter",
    "transpose2d_holes",
    "transpose1d_input",
    "transpose1d_weight",
    "transpose1d_bias",
    "transpose1d_joint",
    "transpose3d_input",
    "transpose3d_weight",
    "transpose3d_bias",
    "transpose3d_joint",
    "cudnn_transpose_input",
    "cudnn_transpose_weight",
    "cudnn_transpose_joint",
    "cudnn_conv_depthwise",
    "cudnn_conv_gemm",
    "cudnn_conv_direct",
    "cudnn_conv_split",
    "cudnn_conv_volume",
    "cudnn_conv_line",
    "cudnn_conv_large3d",
    "im2col3d_input",
    "im2col3d_weight",
    "im2col3d_bias",
    "im2col3d_joint",
    "convolution_direct_input",
    "convolution_direct_weight",
    "convolution_direct_bias",
    "convolution_direct_joint",
    "convolution_transpose_input",
    "convolution_transpose_weight",
    "convolution_transpose_bias",
    "convolution_transpose_joint",
    "convolution_wide_input",
    "convolution_wide_weight",
    "convolution_wide_joint",
    "convolution_linear_joint",
    "convolution_volume_joint",
    "convolution_devolume_joint",
    "im2col_input",
    "im2col_weight",
    "im2col_joint",
    "im2col_joint_double",
    "override_1d_input",
    "override_2d_input",
    "override_mask_input",
    "override_mask_weight",
    "override_mask_bias",
    "override_mask_joint",
    "depthwise3d_input",
    "depthwise3d_weight",
    "depthwise3d_bias",
    "depthwise3d_joint",
    "nnpack_input",
    "nnpack_weight",
    "nnpack_bias",
    "nnpack_joint",
    "sct2d_dot_input",
    "sct2d_dot_weight",
    "sct2d_dot_bias",
    "sct2d_dot_joint",
    "sct2d_fma_input",
    "sct2d_fma_weight",
    "sct2d_fma_bias",
    "sct2d_fma_joint",
    "sct2d_fma_input_double",
    "sct2d_fma_weight_double",
    "sct2d_fma_bias_double",
    "sct2d_fma_joint_double",
    "dilated3d",
    "dilated2d_1x1",
    "dilated2d_taps",
    "dilated2d_double",
    "slow_conv_1x1_input",
    "slow_conv_1x1_weight",
    "slow_conv_1x1_bias",
    "slow_conv_1x1_joint",
    "slow_conv_dot_input",
    "slow_conv_dot_weight",
    "slow_conv_dot_bias",
    "slow_conv_dot_joint",
    "slow_conv_fma_input_double",
    "slow_conv_fma_weight_double",
    "slow_conv_fma_bias_double",
    "slow_conv_fma_joint_double",
    "slow_conv_fma_mask_input_double",
    "slow_conv_fma_mask_weight_double",
    "slow_conv_fma_mask_bias_double",
    "slow_conv_fma_mask_joint_double",
)


def _tbc(op, config, rand, generated):
    import torch
    import flag_gems as fg

    tail = config == "tail"
    bias = op.endswith("_bias")
    joint = op == "conv_tbc_joint"
    if "boundary" in op:
        t, b, p = (17, 3, 1) if tail else (32, 4, 1)
    elif joint:
        t, b, p = (131, 2, 1) if tail else (128, 4, 1)
    else:
        t, b, p = (66, 2, 0) if tail else (130, 4, 0)
    ci, co = (11, 13) if tail else (16, 32)
    inputs = dict(
        x=rand(t, b, ci) * 0.25, weight=rand(3, ci, co) * 0.25, bias=rand(co) * 0.25
    )

    def forward(x, w, b):
        return fg.conv_tbc(x, w, b, p)

    def reference(x, w, b):
        return torch.nn.functional.conv1d(
            x.permute(1, 2, 0), w.permute(2, 1, 0), b, padding=p
        ).permute(2, 0, 1)

    def backward(xs, ys, dy):
        if not bias:
            return fg.conv_tbc_backward(dy[0], *xs, p)
        if generated:
            from flag_gems.ops.conv_tbc import conv_tbc_vjp

            return conv_tbc_vjp(dy[0], *xs, p, needs=(False, False, True))[2]
        from flag_gems.ops.conv_tbc_backward import _triton_col_sum

        return _triton_col_sum(dy[0].reshape(-1, co))

    copies = (
        ("_copy_value_kernel_rank_1",) if inputs["x"].dtype != torch.float32 else ()
    )
    active = ("bias",) if bias else tuple(inputs)
    return Case(
        inputs,
        active,
        forward,
        reference,
        backward,
        handwritten_launches=1 if bias else 3,
        generated_launches=2 if joint else 1,
        preprocess=copies * 4,
        postprocess=copies * len(active),
    )


def make(op, config, rand, generated):
    import flag_gems as fg
    from torch.nn.functional import conv2d

    if op.startswith("conv_tbc_"):
        return _tbc(op, config, rand, generated)
    if op.startswith("cudnn_residual_"):
        return _residual(op, config, rand, generated)

    if op.startswith("cudnn_relu_") or op in ("cudnn_conv_joint", "cudnn_conv_filter"):
        return _activated(op, config, rand, generated)

    if op.startswith("thnn_"):
        return _thnn(op, config, rand, generated)

    if op == "transpose2d_scalar":
        return _transpose2d_scalar(config, rand)

    if op.startswith("transpose2d_"):
        return _transpose2d(op, config, rand, generated)

    if op.startswith(("transpose1d_", "transpose3d_")):
        return _transpose_line_volume(op, config, rand, generated)

    if op.startswith("cudnn_transpose_"):
        return _cudnn_transpose_line_volume(op, config, rand, generated)

    if op.startswith("cudnn_conv_"):
        return _cudnn(op, config, rand)

    if op.startswith("im2col3d_"):
        return _im2col3d(op, config, rand, generated)

    if op.startswith("convolution_"):
        return _generic(op, config, rand)

    if op.startswith("im2col_"):
        return _im2col(op, config, rand, generated)

    if op.startswith("override_"):
        return _override(op, config, rand)

    if op.startswith("depthwise3d_"):
        return _depthwise(op, config, rand, generated)

    if op.startswith("nnpack_"):
        return _nnpack(op, config, rand, generated)

    if op.startswith("sct2d_"):
        return _transpose(op, config, rand, generated)

    if op == "dilated3d":
        from torch.nn.functional import conv3d

        ci, co, d, h, w = (3, 5, 7, 8, 9) if config == "tail" else (8, 8, 8, 8, 8)
        k, st, pad, dilation = (3, 3, 3), (2, 2, 2), (2, 2, 2), (2, 2, 2)
        inputs = dict(x=rand(2, ci, d, h, w), w=rand(co, ci, *k))
        return Case(
            inputs,
            tuple(inputs),
            lambda x, w: fg.slow_conv_dilated3d(x, w, k, None, st, pad, dilation),
            lambda x, w: conv3d(x, w, None, st, pad, dilation),
            lambda xs, ys, dy: fg.slow_conv_dilated3d_backward(
                dy[0], *xs, k, st, pad, dilation
            ),
            handwritten_launches=2,
        )

    if op.startswith("dilated2d_"):
        return _dilated2d(op, config, rand, generated)

    kind = op.split("_")[2]
    variant = op.removesuffix("_double").split("_")[-1]
    standalone = "_mask_" in op
    f64 = kind == "fma"
    tail = config == "tail"
    ci, co = (5, 7) if tail else (16, 16)
    if variant == "weight":
        # One reduction tile. Also measure a split weight reduction in
        # the joint profile, where the frozen implementation requires it.
        n, h, w = (1, 5, 7) if tail else (1, 6, 8)
    elif variant == "joint":
        n, h, w = (2, 17, 19) if tail else (2, 16, 16)
    else:
        n, h, w = (1, 9, 11) if tail else (2, 16, 16)
    kernel, stride, padding = {
        "1x1": ((1, 1), (1, 1), (0, 0)),
        "dot": ((3, 2), (2, 1), (1, 0)),
        "fma": ((2, 3), (1, 2), (1, 1)),
    }[kind]
    inputs = dict(input=rand(n, ci, h, w), weight=rand(co, ci, *kernel), bias=rand(co))
    active = tuple(inputs) if variant == "joint" else (variant,)

    def forward(x, w, b):
        return fg._slow_conv2d_forward(x, w, kernel, b, stride, padding)

    def reference(x, w, b):
        return conv2d(x, w, b, stride, padding)

    if standalone:
        mask = tuple(key in active for key in inputs)

        def backward(xs, ys, dy):
            dx = fg.ops._slow_conv2d_backward(
                dy[0], xs[0], xs[1], kernel, stride, padding, mask
            )
            return tuple(g for g in dx if g is not None)

        count = {"input": 1, "weight": 1, "bias": 2, "joint": 3}[variant]
        return Case(
            inputs, active, forward, reference, backward, handwritten_launches=count
        )
    count = (
        len(active)
        if f64
        else {"input": 1, "weight": 1, "bias": 4, "joint": 5}[variant]
    )
    return autograd_case(inputs, active, forward, reference, handwritten_launches=count)


def _dilated2d(op, config, rand, generated):
    import flag_gems as fg
    from torch.nn.functional import conv2d

    small = op.endswith("1x1")
    tail = config == "tail"
    ci, co = (3, 5) if tail else (4, 8)
    # The original backward views a batched matmul as a single filter.
    # One batch also keeps im2col within the smallest autotuned tile.
    k, stride, pad, dilation = (
        ((1, 1), (1, 1), (0, 0), (1, 1)) if small else ((3, 2), (1, 2), (2, 0), (2, 1))
    )
    h, w = ((5, 6) if tail else (4, 8)) if small else ((5, 11) if tail else (6, 10))
    inputs = dict(x=rand(1, ci, h, w), w=rand(co, ci, *k))

    def forward(x, w):
        return fg.slow_conv_dilated2d(x, w, k, None, stride, pad, dilation)

    def reference(x, w):
        return conv2d(x, w, None, stride, pad, dilation)

    def backward(xs, ys, dy):
        return fg.slow_conv_dilated2d_backward(dy[0], *xs, k, stride, pad, dilation)

    return Case(
        inputs,
        tuple(inputs),
        forward,
        reference,
        backward,
        handwritten_launches=2,
        kernel_scope=False,
    )


def _transpose(op, config, rand, generated):
    import torch
    from torch.nn.functional import conv_transpose2d
    import triton
    from importlib import import_module

    m = import_module("flag_gems.ops.slow_conv_transpose2d")
    tail = config == "tail"
    kind, activity = op.split("_")[1:3]
    if kind == "dot":
        ci, co = (17, 19) if tail else (32, 32)
    else:
        ci, co = (3, 5) if tail else (8, 8)
    n, h, w = (2, 7, 9) if tail else (2, 8, 8)
    k, st, pad, extra, dil = (3, 2), (2, 1), (1, 1), (1, 0), (1, 2)
    inputs = dict(input=rand(n, ci, h, w), weight=rand(ci, co, *k), bias=rand(co))
    active = tuple(inputs) if activity == "joint" else (activity,)

    def forward(x, w, b):
        return m.slow_conv_transpose2d(x, w, k, b, st, pad, extra, dil)

    def reference(x, w, b):
        return conv_transpose2d(x, w, b, st, pad, extra, 1, dil)

    if generated or activity == "joint":
        return autograd_case(
            inputs, active, forward, reference, handwritten_launches=len(active)
        )

    def backward(xs, ys, dy):
        x, weight, _ = xs
        g = dy[0]
        if activity == "bias":
            return m._grad_bias(g, co)
        # Mirror _backward's exact choices without charging work on
        # the other operand. The original autograd node computes both.
        operand = weight if activity == "input" else x
        shape = (ci, h, w, co, *g.shape[2:], n)
        opts = dict(KH=k[0], KW=k[1], ACC64=x.dtype == torch.float64, num_warps=4)
        if activity == "input":
            dx = torch.empty_like(x)
            fn = m._sct2d_grad_input
            block = 128
            grid = (triton.cdiv(x.numel(), block),)
        else:
            dx = torch.empty_like(weight)
            fn = m._sct2d_grad_weight
            block = min(m._pow2(ci * co), 256)
            grid = (triton.cdiv(ci * co, block), k[0] * k[1])
        fn[grid](
            g,
            operand,
            dx,
            *shape,
            *g.stride(),
            *operand.stride(),
            *st,
            *pad,
            *dil,
            BLOCK=block,
            **opts,
        )
        return dx

    return Case(inputs, active, forward, reference, backward)


def _nnpack(op, config, rand, generated):
    from torch.nn.functional import conv2d
    import torch
    import triton
    from importlib import import_module

    m = import_module("flag_gems.ops.nnpack_spatial_convolution")
    activity = op.split("_")[1]
    n, ci, co, h, w = (2, 3, 5, 7, 9) if config == "tail" else (2, 8, 8, 8, 8)
    k, pad = (3, 3), (1, 1)
    st = (2, 1) if config == "tail" else (1, 1)
    inputs = dict(input=rand(n, ci, h, w), weight=rand(co, ci, *k), bias=rand(co))
    active = tuple(inputs) if activity == "joint" else (activity,)

    def forward(x, w, b):
        return m.nnpack_spatial_convolution(x, w, b, pad, st)

    def reference(x, w, b):
        return conv2d(x, w, b, st, pad)

    if generated or activity == "joint":
        return autograd_case(
            inputs, active, forward, reference, handwritten_launches=len(active)
        )

    def backward(xs, ys, dy):
        x, weight, bias = xs
        g = dy[0]
        # Match _backward, which unconditionally computes all three.
        opts = dict(num_warps=4, BLOCK_OC=max(16, m._p2(co)))
        oh, ow = g.shape[2:]
        shape = (n, ci, h, w, co, oh, ow, *pad, *st)
        dx = torch.zeros_like(dict(zip(inputs, xs))[activity])
        if activity == "bias":
            m._conv_bwd_b_kernel[(4,)](
                g, dx, n, co, oh, ow, *g.stride(), NSPLIT=4, BLOCK_SP=64, **opts
            )
        elif activity == "input":
            bw = max(16, min(64, m._p2(w)))
            m._conv_bwd_x_kernel[(triton.cdiv(w, bw), h, n)](
                g,
                weight,
                dx,
                *shape,
                *g.stride(),
                *weight.stride(),
                *dx.stride(),
                BLOCK_W=bw,
                BLOCK_IC=max(16, m._p2(ci)),
                KH=k[0],
                KW=k[1],
                **opts,
            )
        else:
            m._conv_bwd_w_kernel[(4, *k)](
                g,
                x,
                dx,
                *shape,
                *k,
                *g.stride(),
                *x.stride(),
                NSPLIT=4,
                BLOCK_SP=64,
                BLOCK_IC=max(16, m._p2(ci)),
                **opts,
            )
        return dx

    return Case(inputs, active, forward, reference, backward)


def _depthwise(op, config, rand, generated):
    import torch
    import triton
    import flag_gems as fg
    from torch.nn.functional import conv3d
    from importlib import import_module

    m = import_module("flag_gems.ops.conv_depthwise3d_backward")
    activity = op.split("_")[1]
    n, c, d, h, w = (2, 3, 5, 7, 9) if config == "tail" else (2, 4, 8, 8, 8)
    k, st, pad, dl = (2, 2, 3), (1, 1, 1), (0, 1, 1), (1, 2, 1)
    inputs = dict(input=rand(n, c, d, h, w), weight=rand(c, 1, *k), bias=rand(c))
    active = tuple(inputs) if activity == "joint" else (activity,)

    def forward(x, w, b):
        return fg.conv_depthwise3d(x, w, k, b, st, pad, dl)

    def reference(x, w, b):
        return conv3d(x, w, b, st, pad, dl, groups=c)

    launches = dict(input=1, weight=2, bias=2, joint=5)[activity]
    if generated or activity == "joint":
        copies = (
            ("_copy_value_kernel_rank_1",)
            if inputs["input"].dtype != torch.float32
            else ()
        )
        return autograd_case(
            inputs,
            active,
            forward,
            reference,
            handwritten_launches=launches,
            preprocess=copies * 4,
            postprocess=copies * len(active),
        )

    def backward(xs, ys, dy):
        # The public entry always computes both operand paths. Invoke
        # its original launches and reductions for one operand at a time.
        x, weight, bias = xs
        g = dy[0]
        od, oh, ow = g.shape[2:]
        dx = torch.empty_like(dict(zip(inputs, xs))[activity])
        if activity == "input":
            planes = n * c * d
            width = max(triton.next_power_of_2(w), 16)
            bw = min(width, m._MAX_TILE_ELEMS)
            cols = triton.cdiv(width, bw)

            def grid(meta):
                return m._grid(planes * triton.cdiv(h, meta["ROWS"]) * cols)

            m._dw3d_gi_autotuned[grid](
                planes,
                g,
                weight,
                dx,
                d,
                h,
                w,
                c,
                od,
                oh,
                ow,
                *g.stride(),
                *weight.stride()[1:],
                *dx.stride(),
                *st,
                *pad,
                *dl,
                *k,
                bw,
                NCB=cols,
                ACC_F64=False,
            )
            return dx
        window = n * od * oh * ow
        splits = triton.cdiv(window, m._RED_BLOCK)
        taps = dx.numel()
        partial = torch.empty((taps, splits), device=x.device, dtype=torch.float32)
        options = dict(BLOCK=m._RED_BLOCK, num_warps=4, ACC_F64=False)
        if activity == "weight":
            m._dw3d_gw_kernel[m._grid(taps * splits)](
                g,
                x,
                partial,
                taps,
                window,
                splits,
                od,
                oh,
                ow,
                d,
                h,
                w,
                *g.stride(),
                *x.stride(),
                *st,
                *pad,
                *dl,
                *k,
                **options,
            )
            m._run_split_reduce(
                partial,
                splits,
                dx,
                m._dw3d_gw_reduce_kernel,
                taps,
                (*dx.stride()[1:], *k),
            )
        else:
            m._dw3d_gb_kernel[m._grid(c * splits)](
                g, partial, window, splits, od, oh, ow, c, *g.stride(), **options
            )
            m._run_split_reduce(
                partial, splits, dx, m._dw3d_gb_reduce_kernel, c, dx.stride()
            )
        return dx

    return Case(
        inputs, active, forward, reference, backward, handwritten_launches=launches
    )


def _override(op, config, rand):
    import flag_gems as fg
    from torch.nn.functional import conv1d, conv2d

    _, abi, activity = op.split("_")
    n = 1 if activity == "bias" else 2
    ci, co, h, w = (3, 5, 7, 9) if config == "tail" else (8, 8, 8, 8)
    groups = 2
    dim = 1 if abi == "1d" else 2
    shape = (h, w)[:dim]
    k, st, pad, dl = (3, 2)[:dim], (2, 1)[:dim], (1, 1)[:dim], (1, 2)[:dim]
    params = (st, pad, dl, False, (0,) * dim, groups)
    inputs = dict(
        input=rand(n, groups * ci, *shape),
        weight=rand(groups * co, ci, *k),
        bias=rand(groups * co),
    )
    active = tuple(inputs) if activity == "joint" else (activity,)
    mask = tuple(key in active for key in inputs)

    def forward(x, w, b):
        return fg.convolution_overrideable(x, w, b, *params)

    def reference(x, w, b):
        return (conv1d if dim == 1 else conv2d)(x, w, b, st, pad, dl, groups)

    def backward(xs, ys, dy):
        args = (dy[0], xs[0], xs[1], *params)
        if abi != "mask":
            return fg.convolution_overrideable_backward(*args)
        grads = fg.convolution_backward_overrideable(*args, mask)
        return tuple(g for g in grads if g is not None)

    return Case(
        inputs,
        active,
        forward,
        reference,
        backward,
        handwritten_launches=4 if activity == "joint" else 1,
    )


def _im2col(op, config, rand, generated):
    import flag_gems as fg
    from torch.nn.functional import conv2d

    activity = op.split("_")[1]
    ci, co, h, w = (3, 5, 7, 9) if config == "tail" else (16, 16, 8, 8)
    groups = 2 if config == "tail" else 1
    k, st, pad, dl = (3, 2), (1, 1), (1, 1), (1, 1)
    params = (st, pad, dl, False, (0, 0), groups)
    inputs = dict(
        input=rand(2, groups * ci, h, w),
        weight=rand(groups * co, ci, *k),
        bias=rand(groups * co),
    )
    active = tuple(inputs) if activity == "joint" else (activity,)

    def forward(x, w, b):
        return fg.conv2d(x, w, b, st, pad, dl, groups)

    def reference(x, w, b):
        return conv2d(x, w, b, st, pad, dl, groups)

    if generated or activity == "joint":
        return autograd_case(
            inputs,
            active,
            forward,
            reference,
            handwritten_launches=2 if activity == "joint" else 1,
        )

    def backward(xs, ys, dy):
        args = (dy[0], xs[0], xs[1], *params)
        if activity == "input":
            return fg.convolution_overrideable_backward(*args)
        return fg.convolution_backward_overrideable(*args, (False, True, False))[1]

    return Case(inputs, active, forward, reference, backward)


def _generic(op, config, rand):
    import flag_gems as fg
    from torch.nn import functional as F

    _, kind, activity = op.split("_")
    dim = {"linear": 1, "volume": 3, "devolume": 3}.get(kind, 2)
    transposed = kind in ("transpose", "devolume")
    n, groups = 2, 2
    ci, co = (8, 8) if kind == "wide" else (6, 10)
    shape = ((7, 9, 5) if config == "tail" else (8, 8, 6))[:dim]
    k, st, pad, dl = (3, 2, 2)[:dim], (2, 1, 2)[:dim], (1, 1, 1)[:dim], (1, 2, 1)[:dim]
    extra = tuple(s - 1 if transposed else 0 for s in st)
    params = (st, pad, dl, transposed, extra, groups)
    wc = (ci, co // groups) if transposed else (co, ci // groups)
    inputs = dict(input=rand(n, ci, *shape), weight=rand(*wc, *k), bias=rand(co))
    active = tuple(inputs) if activity == "joint" else (activity,)
    mask = tuple(key in active for key in inputs)

    def forward(x, w, b):
        return fg.convolution(x, w, b, *params)

    def reference(x, w, b):
        if transposed:
            return (F.conv_transpose1d, F.conv_transpose2d, F.conv_transpose3d)[
                dim - 1
            ](x, w, b, st, pad, extra, groups, dl)
        return (F.conv1d, F.conv2d, F.conv3d)[dim - 1](x, w, b, st, pad, dl, groups)

    def backward(xs, ys, dy):
        grads = fg.convolution_backward(dy[0], xs[0], xs[1], [co], *params, mask)
        return tuple(g for g in grads if g is not None)

    launches = 2 if kind == "wide" and activity in ("joint", "weight") else 1
    return Case(
        inputs, active, forward, reference, backward, handwritten_launches=launches
    )


def _im2col3d(op, config, rand, generated):
    import flag_gems as fg
    from torch.nn.functional import conv3d

    activity = op.split("_")[1]
    shape = (7, 9, 5) if config == "tail" else (8, 8, 6)
    k, st, pad, dl = (3, 2, 2), (2, 1, 2), (1, 1, 1), (1, 2, 1)
    params = (st, pad, dl, False, (0, 0, 0), 2)
    inputs = dict(input=rand(2, 6, *shape), weight=rand(10, 3, *k), bias=rand(10))
    active = tuple(inputs) if activity == "joint" else (activity,)

    def forward(x, w, b):
        return fg.conv3d(x, w, b, st, pad, dl, 2)

    def reference(x, w, b):
        return conv3d(x, w, b, st, pad, dl, 2)

    if generated and activity != "input":
        return autograd_case(inputs, active, forward, reference)

    def backward(xs, ys, dy):
        args = (dy[0], xs[0], xs[1])
        if activity == "input":
            return fg.convolution_overrideable_backward(*args, *params)
        mask = tuple(key in active for key in inputs)
        grads = fg.convolution_backward(*args, [10], *params, mask)
        return tuple(g for g in grads if g is not None)

    return Case(inputs, active, forward, reference, backward)


def _cudnn(op, config, rand):
    import flag_gems as fg
    from torch.nn.functional import conv1d, conv2d, conv3d

    tail = config == "tail"
    key = op.removeprefix("cudnn_conv_")
    ci, co, groups, shape, k = {
        "depthwise": (3, 6, 3, (17, 15) if tail else (16, 16), (3, 3)),
        "gemm": (17, 19, 1, (23, 29) if tail else (32, 32), (1, 1)),
        "direct": (6, 10, 2, (17, 21) if tail else (16, 24), (3, 2)),
        "split": (6, 10, 2, (7, 9) if tail else (8, 8), (3, 2)),
        "volume": (4, 6, 2, (7, 9, 5) if tail else (8, 8, 6), (2, 2, 3)),
        "line": (17, 11, 1, (25,) if tail else (32,), (3,)),
        "large3d": (16, 8, 1, (7, 9, 5) if tail else (8, 8, 6), (2, 2, 2)),
    }[key]
    dim = len(shape)
    pad = (0,) * dim if key == "gemm" else (1,) * dim
    st = (1,) * dim if key == "gemm" else (2, 1, 1)[:dim]
    dl = (1,) * dim
    params = (pad, st, dl, groups, False, False, False)
    inputs = dict(input=rand(2, ci, *shape), weight=rand(co, ci // groups, *k))

    def forward(x, w):
        return fg.cudnn_convolution(x, w, *params)

    def reference(x, w):
        return (conv1d, conv2d, conv3d)[dim - 1](x, w, None, st, pad, dl, groups)

    def backward(xs, ys, dy):
        return fg.cudnn_convolution_backward(dy[0], *xs, *params)

    count = 1 if key in ("depthwise", "gemm", "direct") else 2
    return Case(
        inputs, ("input",), forward, reference, backward, handwritten_launches=count
    )


def _cudnn_transpose_line_volume(op, config, rand, generated):
    import flag_gems as fg
    from torch.nn.functional import conv_transpose2d

    activity = op.split("_")[-1]
    h, w = (7, 9) if config == "tail" else (8, 8)
    st, pad, extra, dl, groups = (2, 1), (1, 1), (1, 0), (1, 2), 2
    inputs = dict(input=rand(2, 6, h, w), weight=rand(6, 5, 3, 2))
    active = tuple(inputs) if activity == "joint" else (activity,)

    def forward(x, w):
        return fg.cudnn_convolution_transpose(
            x, w, pad, extra, st, dl, groups, False, False, False
        )

    def reference(x, w):
        return conv_transpose2d(x, w, None, st, pad, extra, groups, dl)

    count = len(active)
    if generated or activity == "weight":
        return autograd_case(
            inputs, active, forward, reference, handwritten_launches=count
        )

    def backward(xs, ys, dy):
        # _k_main in the frozen input path indexes a Triton scalar
        # with a slice. Use the same library's general transpose VJP.
        mask = ("input" in active, "weight" in active, False)
        grads = fg.convolution_backward(
            dy[0], *xs, None, st, pad, dl, True, extra, groups, mask
        )
        return tuple(g for g in grads if g is not None)

    return Case(
        inputs, active, forward, reference, backward, handwritten_launches=count
    )


def _transpose_line_volume(op, config, rand, generated):
    import flag_gems as fg
    import torch.nn.functional as F

    name, activity = op.split("_")
    rank = 1 if name == "transpose1d" else 3
    shape = ((7, 9, 5) if config == "tail" else (8, 8, 6))[:rank]
    k, st, pad, dl = (3, 2, 2)[:rank], (2, 1, 2)[:rank], (1,) * rank, (1, 2, 1)[:rank]
    extra = tuple(s - 1 for s in st)
    params = (st, pad, dl, True, extra, 2)
    inputs = dict(input=rand(2, 6, *shape), weight=rand(6, 5, *k), bias=rand(10))
    active = tuple(inputs) if activity == "joint" else (activity,)

    def forward(x, w, b):
        return getattr(fg, "conv_" + name)(x, w, b, st, pad, extra, 2, dl)

    def reference(x, w, b):
        return getattr(F, "conv_" + name)(x, w, b, st, pad, extra, 2, dl)

    if generated and activity != "input":
        return autograd_case(inputs, active, forward, reference)

    def backward(xs, ys, dy):
        args = (dy[0], xs[0], xs[1])
        if activity == "input":
            return fg.convolution_overrideable_backward(*args, *params)
        mask = tuple(key in active for key in inputs)
        grads = fg.convolution_backward(*args, [10], *params, mask)
        return tuple(g for g in grads if g is not None)

    return Case(inputs, active, forward, reference, backward)


def _transpose2d(op, config, rand, generated):
    import flag_gems as fg
    from torch.nn.functional import conv_transpose2d

    key = op.removeprefix("transpose2d_")
    h, w = (5, 7) if config == "tail" else (6, 8)
    ci, co, k, st, pad, extra, groups, dl, bias = {
        "pointwise": (6, 5, (1, 1), (1, 1), (0, 0), (0, 0), 2, (1, 1), True),
        "stride2": (17, 19, (3, 3), (2, 2), (1, 1), (0, 0), 1, (1, 1), False),
        "direct": (17, 19, (3, 2), (2, 2), (1, 1), (0, 0), 1, (1, 1), False),
        "residue": (6, 5, (3, 2), (2, 1), (1, 1), (1, 0), 2, (1, 2), True),
        "static": (64, 9, (5, 5), (2, 2), (2, 2), (1, 0), 1, (1, 1), True),
        "scatter": (6, 5, (2, 2), (4, 3), (1, 1), (1, 2), 2, (2, 1), False),
        "holes": (6, 5, (2, 2), (4, 3), (1, 1), (1, 2), 2, (2, 1), True),
    }[key]
    inputs = dict(input=rand(2, ci, h, w), weight=rand(ci, co, *k))
    if bias:
        inputs["bias"] = rand(groups * co)
    active = tuple(inputs) if bias else ("input",)

    def forward(x, w, b=None):
        return fg.conv_transpose2d(x, w, b, st, pad, extra, groups, dl)

    def reference(x, w, b=None):
        return conv_transpose2d(x, w, b, st, pad, extra, groups, dl)

    def backward(xs, ys, dy):
        args = (dy[0], xs[0], xs[1])
        params = (st, pad, dl, True, extra, groups)
        if key in ("direct", "stride2"):
            # The frozen overrideable kernel applies the channel-tile
            # offset twice once a group spans multiple tiles.
            return fg.convolution_backward(*args, None, *params, (True, False, False))[
                0
            ]
        if not bias:
            return fg.convolution_overrideable_backward(*args, *params)
        return fg.convolution_backward(
            *args, [groups * co], *params, (True, True, True)
        )

    count = 2 if key == "static" else 1
    if generated:
        copy = ("_copy_value_kernel_rank_1",) if key == "static" else ()
        return autograd_case(
            inputs,
            active,
            forward,
            reference,
            generated_launches={"static": 4, "holes": 2}.get(key, 1),
            handwritten_launches=count,
            # CUDA loads FP16/BF16 directly and only rounds the three
            # shared FP32 shadows after the four residue pullbacks.
            preprocess=() if fg.runtime.device.vendor_name == "nvidia" else copy * 4,
            postprocess=copy * 3,
        )
    return Case(
        inputs, active, forward, reference, backward, handwritten_launches=count
    )


def _transpose2d_scalar(config, rand):
    import torch
    import triton
    import flag_gems as fg
    from flag_gems.ops.conv_transpose2d import _conv_transpose2d_general_kernel
    from torch.nn.functional import conv_transpose2d

    h, w = (5, 7) if config == "tail" else (6, 8)
    k, st, pad, dl, extra = (3, 2), (2, 1), (1, 1), (1, 2), (1, 0)
    inputs = dict(input=rand(2, 6, h, w), weight=rand(6, 5, *k))

    def forward(x, w):
        out = torch.empty(
            (x.shape[0], 10, 2 * x.shape[2], x.shape[3]), device=x.device, dtype=x.dtype
        )
        grid = (triton.cdiv(out.numel(), 128),)
        _conv_transpose2d_general_kernel[grid](
            x,
            w,
            None,
            out,
            out.numel(),
            *x.shape,
            *out.shape[1:],
            *k,
            5,
            3,
            *st,
            *pad,
            *dl,
            False,
            BLOCK_SIZE=128,
            num_warps=4,
        )
        return out

    def reference(x, w):
        return conv_transpose2d(x, w, None, st, pad, extra, 2, dl)

    def backward(xs, ys, dy):
        return fg.convolution_overrideable_backward(
            dy[0], *xs, st, pad, dl, True, extra, 2
        )

    return Case(inputs, ("input",), forward, reference, backward)


def _thnn(op, config, rand, generated):
    import flag_gems as fg
    from torch.nn.functional import conv2d

    _, kind, activity = op.removesuffix("_double").split("_")
    tail = config == "tail"
    ci, co = (5, 7) if tail else (16, 16)
    if activity == "weight":
        n, h, w = (1, 5, 7) if tail else (1, 6, 8)
    elif activity == "joint":
        n, h, w = (2, 17, 19) if tail else (2, 16, 16)
    else:
        n, h, w = (1, 9, 11) if tail else (2, 16, 16)
    k, st, pad = ((3, 2), (2, 1), (1, 0)) if kind == "dot" else ((2, 3), (1, 2), (1, 1))
    inputs = dict(input=rand(n, ci, h, w), weight=rand(co, ci, *k), bias=rand(co))
    active = tuple(inputs) if activity == "joint" else (activity,)

    def forward(x, w, b):
        return fg.thnn_conv2d(x, w, k, b, st, pad)

    def reference(x, w, b):
        return conv2d(x, w, b, st, pad)

    if generated:
        return autograd_case(inputs, active, forward, reference)

    def backward(xs, ys, dy):
        mask = tuple(key in active for key in inputs)
        result = fg.ops._slow_conv2d_backward(dy[0], *xs[:2], k, st, pad, mask)
        return tuple(g for g in result if g is not None)

    count = {
        "input": 1,
        "weight": 1,
        "bias": 4 if kind == "dot" else 2,
        "joint": 5 if kind == "dot" else 3,
    }[activity]
    return Case(
        inputs, active, forward, reference, backward, handwritten_launches=count
    )


def _activated(op, config, rand, generated):
    import flag_gems as fg
    import torch
    from torch.nn.functional import conv1d, conv2d, conv3d

    tail = config == "tail"
    if op == "cudnn_relu_epilogue":
        from flag_gems.ops.cudnn_convolution_relu import relu_epi_func

        inputs = dict(input=rand(7, 31 if tail else 32))
        inputs["input"][:, 0] = 0.0
        if generated:
            from flag_gems.ops.cudnn_convolution_relu import _relu_epilogue

            return autograd_case(inputs, ("input",), _relu_epilogue, torch.relu)
        return Case(
            inputs,
            ("input",),
            relu_epi_func,
            torch.relu,
            lambda xs, ys, dy: fg.threshold_backward(dy[0], ys[0], 0.0),
        )
    activated = op.startswith("cudnn_relu_")
    bias = activated and op != "cudnn_relu_chain"
    dims = 3 if "_volume_" in op else 1 if "_line_" in op else 2
    shape = ((7, 9, 5) if tail else (8, 8, 6))[:dims]
    st, pad, dl = (2, 1, 1)[:dims], (1,) * dims, (1, 2, 1)[:dims]
    k = (3, 2, 2)[:dims]
    inputs = dict(input=rand(2, 6, *shape), weight=rand(10, 3, *k))
    if bias:
        inputs["bias"] = rand(10)
        inputs["weight"][0].zero_()
        inputs["bias"][0] = 0.0
    if op.endswith("_joint"):
        active = tuple(inputs)
    else:
        active = ("weight",) if op.endswith("_filter") else ("input",)

    def forward(x, w, b=None):
        if activated:
            return fg.cudnn_convolution_relu(x, w, b, st, pad, dl, 2)
        return fg.cudnn_convolution(x, w, pad, st, dl, 2, False, False, False)

    def reference(x, w, b=None):
        conv = (conv1d, conv2d, conv3d)[dims - 1](x, w, b, st, pad, dl, 2)
        return torch.relu(conv) if activated else conv

    if generated:
        return autograd_case(
            inputs,
            active,
            forward,
            reference,
            generated_launches=2 if op == "cudnn_relu_chain" else 1,
        )

    def backward(xs, ys, dy):
        g = fg.threshold_backward(dy[0], ys[0], 0.0) if activated else dy[0]
        mask = tuple(key in active for key in ("input", "weight", "bias"))
        grads = fg.convolution_backward(
            g, *xs[:2], [10] if bias else None, st, pad, dl, False, (0,) * dims, 2, mask
        )
        return tuple(v for v in grads if v is not None)

    return Case(
        inputs,
        active,
        forward,
        reference,
        backward,
        handwritten_launches=2 if activated or op.endswith("_joint") else 1,
    )


def _residual(op, config, rand, generated):
    import flag_gems as fg
    import torch
    import triton
    from torch.nn.functional import conv2d
    from flag_gems.ops.cudnn_convolution_add_relu import (
        _conv_add_relu_epilogue,
        _EPILOGUE_BLOCK,
    )

    h, w = (7, 9) if config == "tail" else (8, 8)
    alpha = -0.75
    active = ("input",)
    if op.endswith("_epilogue"):
        inputs = dict(input=rand(2, 10, h, w), z=rand(2, 10, h, w), bias=rand(10))
        for t in inputs.values():
            if t.ndim == 1:
                t[0] = 0
            else:
                t[:, 0] = 0

        def forward(x, z, b):
            y = torch.empty_like(x)
            total = y.numel()
            grid = (triton.cdiv(total, _EPILOGUE_BLOCK),)
            _conv_add_relu_epilogue[grid](
                x,
                z,
                b,
                y,
                alpha,
                total,
                h * w,
                10,
                HAS_BIAS=True,
                BLOCK=_EPILOGUE_BLOCK,
            )
            return y

        def reference(x, z, b):
            return torch.relu(x + alpha * z + b[None, :, None, None])

        def backward(xs, ys, dy):
            if generated:
                from flag_gems.ops.cudnn_convolution_add_relu import _epilogue_vjp

                return _epilogue_vjp(*xs, alpha, dy[0], (True, False, False))[0]
            return fg.threshold_backward(dy[0], ys[0], 0.0)

        return Case(inputs, active, forward, reference, backward)
    st, pad, dl = (2, 1), (1, 1), (1, 2)
    inputs = dict(
        input=rand(2, 6, h, w),
        weight=rand(10, 3, 3, 2),
        z=rand(1, 10, 1, 1),
        bias=rand(10),
    )

    def forward(x, w, z, b):
        return fg.cudnn_convolution_add_relu(x, w, z, alpha, b, st, pad, dl, 2)

    def reference(x, w, z, b):
        return torch.relu(conv2d(x, w, b, st, pad, dl, 2) + alpha * z)

    if generated:
        return autograd_case(
            inputs, active, forward, reference, generated_launches=2, replay_launches=1
        )

    def backward(xs, ys, dy):
        g = fg.threshold_backward(dy[0], ys[0], 0.0)
        return fg.convolution_backward(
            g, *xs[:2], [10], st, pad, dl, False, (0, 0), 2, (True, False, False)
        )[0]

    return Case(inputs, active, forward, reference, backward, handwritten_launches=2)
