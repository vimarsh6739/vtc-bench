"""Convolution primals with individual and joint activities."""

if __package__:
    from .contracts import Case, autograd_case
else:
    from contracts import Case, autograd_case

OPS = (
    "cudnn_transpose_input",
    "cudnn_transpose_weight",
    "cudnn_transpose_joint",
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


def make(op, config, rand, generated):
    import flag_gems as fg
    from torch.nn.functional import conv2d

    if op.startswith("cudnn_transpose_"):
        return _cudnn_transpose(op, config, rand, generated)

    if op.startswith("im2col3d_"):
        return _im2col3d(op, config, rand, generated)

    if op.startswith("convolution_"):
        return _generic(op, config, rand)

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


def _cudnn_transpose(op, config, rand, generated):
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
