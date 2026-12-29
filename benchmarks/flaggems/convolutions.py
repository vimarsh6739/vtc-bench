"""Convolution primals with individual and joint activities."""

if __package__:
    from .contracts import Case, autograd_case
else:
    from contracts import Case, autograd_case

OPS = (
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
