"""Affine transformations, padding and sampling with fixed geometric parameters."""

if __package__:
    from .contracts import Case
else:
    from contracts import Case

AFFINE = ("affine_grid", "affine_grid_large", "cudnn_affine", "cudnn_affine_split")
SAMPLE = (
    "grid_2d",
    "grid_2d_border",
    "grid_2d_reflect",
    "grid_2d_nearest",
    "grid_3d",
    "grid_3d_reflect",
    "cudnn_grid",
)
RESIZING = (
    "bicubic",
    "bicubic_wide",
    "bilinear_aa",
    "bilinear_aa_down",
    "bicubic_aa",
    "bicubic_aa_down",
)
OPS = (*RESIZING, *SAMPLE, *AFFINE, "reflection_pad2d_copy")


def make(op, config, rand, generated):
    import flag_gems as fg
    import torch.nn.functional as F

    tail = config == "tail"
    if op in RESIZING:
        cubic = op.startswith("bicubic")
        aa = "_aa" in op
        wide = op == "bicubic_wide"
        if wide:
            src, dest = ((47, 61), (94, 122)) if tail else ((64, 64), (128, 128))
        elif op.endswith("_down"):
            src, dest = ((11, 13), (5, 7)) if tail else ((32, 64), (16, 32))
        else:
            src, dest = ((7, 9), (13, 17)) if tail else ((16, 32), (32, 64))
        mode = "bicubic" if cubic else "bilinear"
        name = ("_upsample_" + mode + "2d_aa") if aa else "upsample_bicubic2d"
        align = tail and not wide
        x = rand(2, 3, *src)
        return Case(
            {"x": x},
            ("x",),
            lambda x: getattr(fg, name)(x, dest, align),
            lambda x: F.interpolate(
                x, size=dest, mode=mode, align_corners=align, antialias=aa
            ),
            lambda xs, ys, dy: getattr(fg, name + "_backward")(
                dy[0], dest, x.shape, align
            ),
            handwritten_launches=2 if wide else 1,
        )
    if op in SAMPLE:
        d = 3 if op.startswith("grid_3d") else 2
        cudnn = op == "cudnn_grid"
        align = cudnn or not tail
        mode = 1 if op.endswith("nearest") else 0
        padding = 2 if op.endswith("reflect") else int(op.endswith("border"))
        # Use dyadic coordinates with a fractional pixel offset to separate
        # floating-point error from the choice of subgradient at a kink.
        side = (8 if tail else 16) + int(align)
        shape = (5, 11, 13)[-d:] if tail else (8, 16, 32)[-d:]
        x = rand(2, 3, *([side] * d))
        coords = rand(2, *shape, d)
        coords = ((coords.float().mul(6).round().clamp(-11, 11) + 0.25) / 8).to(x.dtype)

        def sample(x, g):
            if cudnn:
                return fg.cudnn_grid_sampler(x, g)
            fn = fg.grid_sampler_2d if d == 2 else fg.grid_sampler_3d
            return fn(x, g, mode, padding, align)

        def bwd(xs, ys, dy):
            if cudnn:
                return fg.cudnn_grid_sampler_backward(*xs, dy[0])
            fn = fg.grid_sampler_2d_backward if d == 2 else fg.grid_sampler_3d_backward
            return fn(dy[0], *xs, mode, padding, align, (True, True))

        return Case(
            {"x": x, "grid": coords},
            ("x", "grid"),
            sample,
            lambda x, g: F.grid_sample(
                x,
                g,
                mode=("bilinear", "nearest")[mode],
                padding_mode=("zeros", "border", "reflection")[padding],
                align_corners=align,
            ),
            bwd,
        )
    if op == "reflection_pad2d_copy":
        pad = (0,) * 4
        x = rand(2, 3, 19, 23) if tail else rand(4, 8, 64, 64)
        return Case(
            {"x": x},
            ("x",),
            lambda x: fg.reflection_pad2d(x, pad),
            lambda x: F.pad(x, pad, "reflect"),
            lambda xs, ys, dy: fg.reflection_pad2d_backward(dy[0], xs[0], pad),
        )
    if op in AFFINE:
        cudnn = op.startswith("cudnn")
        large = op.endswith(("large", "split"))
        # The frozen generic implementation reads theta without a tail
        # mask. Its flattened launch must end on a full tile.
        if large:
            shape = (2, 3, 64, 71) if tail else (4, 3, 64, 96)
        else:
            shape = (8, 3, 8, 19) if tail else (16, 3, 32, 64)
        align = cudnn or not tail
        args = shape if cudnn else (shape, align)
        fn = fg.cudnn_affine_grid_generator if cudnn else fg.affine_grid_generator
        bwd = (
            fg.cudnn_affine_grid_generator_backward
            if cudnn
            else fg.affine_grid_generator_backward
        )
        return Case(
            {"theta": rand(shape[0], 2, 3)},
            ("theta",),
            lambda theta: fn(theta, *args),
            lambda theta: F.affine_grid(theta, shape, align_corners=align),
            lambda xs, ys, dy: bwd(dy[0], *args),
            handwritten_launches=2 if large and cudnn else 1,
        )
    raise KeyError(op)
