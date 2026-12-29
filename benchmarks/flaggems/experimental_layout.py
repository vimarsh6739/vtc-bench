"""Compares materialized layout maps to existing transpose kernels."""

from importlib import import_module
from types import SimpleNamespace

if __package__:
    from .contracts import Case
else:
    from contracts import Case

OPS = (
    "experimental_log_softmax_backward",
    "experimental_log_softmax_interior_backward",
    "experimental_im2col",
    "experimental_replication_pad2d",
    "experimental_upsample_nearest3d",
    "experimental_copy",
    "experimental_unsqueeze_copy",
    "experimental_permute",
    "experimental_rmsnorm",
    "experimental_rmsnorm_loop",
)


def make(op, config, rand, generated):
    import torch
    import torch.nn.functional as F
    import flag_gems as fg

    if op.startswith("experimental_log_softmax"):
        primal = import_module("flag_gems.ops.log_softmax")
        outer = "interior" in op
        if outer:
            shape = (11, 37, 13) if config == "tail" else (32, 128, 64)
        else:
            shape = (67, 73) if config == "tail" else (128, 2048)
        x = rand(*shape)
        x[0].zero_()

        def backward(xs, ys, dy):
            if generated:
                fn = (
                    primal.log_softmax_non_inner_vjp
                    if outer
                    else primal.log_softmax_inner_vjp
                )
                return fn(dy[0], xs[0], ys[0], 1)
            from flag_gems.experimental_ops._log_softmax_backward_data import (
                _log_softmax_backward_data,
            )

            return _log_softmax_backward_data(dy[0], ys[0], 1, x.dtype)

        return Case(
            dict(x=x),
            ("x",),
            lambda a: primal.log_softmax(a, 1),
            lambda a: torch.log_softmax(a, 1),
            backward,
            kernel_scope=not outer,
        )
    name = op.removeprefix("experimental_").removesuffix("_loop")
    mod = import_module(
        "flag_gems.experimental_ops." + name + ("_" if name == "copy" else "")
    )
    tail = config == "tail"
    if name == "copy":
        x = rand(67, 73) if tail else rand(512, 1024)
        target = torch.float64 if x.dtype == torch.float32 else torch.float32

        def backward(xs, ys, dy):
            if generated:
                return mod.source_vjp(dy[0], xs[0])
            from flag_gems.ops.to import to_copy_backward

            return to_copy_backward(dy[0], xs[0].dtype)

        return Case(
            dict(x=x),
            ("x",),
            lambda t: mod.copy__Tensor(torch.empty_like(t, dtype=target), t),
            lambda a: a.clone(),
            backward,
        )
    if name == "im2col":
        x = rand(2, 9, 17, 21) if tail else rand(8, 16, 40, 64)
        params = ((3, 3), (1, 2), (1, 2), (1, 2))

        def backward(xs, ys, dy):
            if generated:
                return mod.primal_vjp(dy[0], xs[0], *params)
            from flag_gems.ops.im2col import im2col_backward

            return im2col_backward(dy[0], xs[0].shape[-2:], *params)

        return Case(
            dict(x=x),
            ("x",),
            lambda a: mod.im2col(a, *params),
            lambda a: F.unfold(a, *params),
            backward,
        )
    if name == "replication_pad2d":
        x = rand(3, 5, 67, 73) if tail else rand(3, 5, 128, 256)
        pad = (1, 2, 3, 1)
        fn = mod.primal_vjp if generated else fg.replication_pad2d_backward
        return Case(
            dict(x=x),
            ("x",),
            lambda a: mod.replication_pad2d(a, pad),
            lambda a: F.pad(a, pad, "replicate"),
            lambda xs, ys, dy: fn(dy[0], xs[0], pad),
            handwritten_launches=2,
        )
    if name == "upsample_nearest3d":
        x = rand(2, 3, 5, 9, 11) if tail else rand(2, 3, 16, 32, 64)
        # The frozen backward loses a row for a 9 to 17 height map.
        # Keep that case in the reference reproducer and fork regression.
        size = (11, 19, 23) if tail else (32, 64, 128)

        def backward(xs, ys, dy):
            if generated:
                return mod.primal_vjp(dy[0], xs[0], size)
            return fg.upsample_nearest3d_backward(dy[0], size, xs[0].shape)

        return Case(
            dict(x=x),
            ("x",),
            lambda a: mod.upsample_nearest3d(a, size),
            lambda a: F.interpolate(a, size=size, mode="nearest"),
            backward,
        )
    if name == "unsqueeze_copy":
        x = rand(17, 21, 11) if tail else rand(32, 64, 256)

        def backward(xs, ys, dy):
            if generated:
                return mod.primal_vjp(dy[0], xs[0], -2)
            from flag_gems.ops.reshape_as import _ReshapeAsMaterialize

            ctx = SimpleNamespace(self_shape=xs[0].shape, target_shape=ys[0].shape)
            return _ReshapeAsMaterialize.backward(ctx, dy[0])[0]

        return Case(
            dict(x=x),
            ("x",),
            lambda a: mod.unsqueeze_copy(a, -2),
            lambda a: a.unsqueeze(-2),
            backward,
            capture_graph=False,
        )
    if name == "permute":
        x = rand(5, 21, 11, 4) if tail else rand(16, 32, 128, 8)
        axes = (2, 0, 3, 1)

        def backward(xs, ys, dy):
            if generated:
                return mod.primal_vjp(dy[0], xs[0], axes)
            from flag_gems.ops._nested_view_from_buffer_backward import (
                _nested_view_from_buffer_backward,
            )

            # One component spans the full input storage, with no overlap.
            point = xs[0]
            view = point.permute(axes)

            def metadata(v):
                return torch.tensor(v, dtype=torch.long, device=point.device)

            return _nested_view_from_buffer_backward(
                dy[0].contiguous().view(-1),
                point.view(-1),
                metadata([view.shape]),
                metadata([view.stride()]),
                metadata([0]),
            ).view_as(point)

        return Case(
            dict(x=x),
            ("x",),
            lambda a: mod.permute(a, axes),
            lambda a: a.permute(axes),
            backward,
            capture_graph=False,
        )
    if name == "rmsnorm":
        m, n = (17, 73) if tail else (256, 1024)
        if op.endswith("_loop"):
            m, n = (17, 4099) if tail else (64, 8192)
        x = rand(m, n)
        x[0].zero_()
        w = rand(n)
        eps = 0.002

        def backward(xs, ys, dy):
            if generated:
                return mod.primal_vjp(dy[0], *xs, eps)
            from flag_gems.ops.rms_norm import rms_norm_forward, rms_norm_backward

            # The vector forward returns only the normalized tensor.
            # Include the cost of recovering the generic derivative's input.
            _, r = rms_norm_forward(xs[0], (n,), xs[1], eps)
            return rms_norm_backward(dy[0], xs[0], r, (n,), xs[1], eps)

        return Case(
            dict(x=x, w=w),
            ("x", "w"),
            lambda a, b: mod.rmsnorm(a, b, eps),
            lambda a, b: F.rms_norm(a, (n,), b, eps),
            backward,
            handwritten_launches=4 + int(x.dtype != torch.float32),
        )
    raise KeyError(op)
