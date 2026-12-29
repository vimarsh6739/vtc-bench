"""Affine transformations, padding and sampling with fixed geometric parameters."""

if __package__:
    from .contracts import Case
else:
    from contracts import Case

AFFINE = ("affine_grid", "affine_grid_large", "cudnn_affine", "cudnn_affine_split")
OPS = (*AFFINE, "reflection_pad2d_copy")


def make(op, config, rand, generated):
    import flag_gems as fg
    import torch.nn.functional as F

    tail = config == "tail"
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
