"""Comparisons along the final and interior axes."""

if __package__:
    from .contracts import Case, autograd_case
else:
    from contracts import Case, autograd_case

AXES = (
    "sum_inner",
    "sum_non_inner",
    "sum_multi",
    "mean_inner",
    "mean_non_inner",
    "mean_non_inner_vec",
    "mean_multi",
)
NAN_SUM = (
    "nansum_inner",
    "nansum_non_inner",
    "nansum_multi",
    "nansum_singleton",
    "nansum",
    "nansum_staged",
)
NAN_MEAN = ("nanmean_inner", "nanmean_non_inner", "nanmean", "nanmean_staged")
LSE = (
    "logsumexp",
    "logsumexp_wide",
    "logsumexp_non_inner",
    "logsumexp_strided",
    "logsumexp_multi",
)
VECTOR = (
    "vector_l2",
    "vector_l2_full",
    "vector_max",
    "vector_min",
    "vector_max_full",
    "vector_min_full",
    "vector_l1",
    "vector_l1_full",
)
OPS = (
    *VECTOR,
    "norm",
    "norm_l1",
    "norm_strided",
    "norm_max",
    "linalg_norm",
    *LSE,
    "special_logsumexp",
    "special_logsumexp_non_inner",
    *NAN_MEAN,
    *NAN_SUM,
    *AXES,
    "sum",
    "mean",
    "masked_softmax",
    "masked_softmax_batch",
    "masked_softmax_source",
    "scaled_softmax",
    "softmax_inner",
    "softmax_non_inner",
    "log_softmax_inner",
    "log_softmax_non_inner",
)


def make(op, config, rand, generated):
    from importlib import import_module
    import torch

    if op == "linalg_norm":
        mod = import_module("flag_gems.ops.linalg_norm")
        if not generated:
            from flag_gems.ops.vector_norm import linalg_vector_norm_backward as manual
        x = rand(7, 13, 41) if config == "tail" else rand(16, 64, 128)
        x[0] = 0

        def backward(xs, ys, dy):
            if generated:
                return mod.linalg_norm_one_vjp(dy[0], xs[0], ys[0], 1)
            return manual(dy[0], xs[0], ys[0], 1, 1)

        return Case(
            {"x": x},
            ("x",),
            lambda x: mod.linalg_norm(x, 1, 1),
            lambda x: torch.linalg.norm(x, 1, 1),
            backward,
        )
    if op in ("norm", "norm_l1", "norm_strided", "norm_max"):
        mod = import_module("flag_gems.ops.norm")
        shape = (7, 13, 41) if config == "tail" else (16, 64, 128)
        p = 1 if op == "norm_l1" else (float("inf") if op == "norm_max" else 2)
        dim = None if op == "norm" else ((0, 2) if op == "norm_strided" else 2)
        x = rand(*shape)
        if op == "norm_max":
            x = x.clamp(-3, 3)
            x[:, :, 0] = 4
            x[::2, :, -1] = -4
        else:
            x[0] = 0

        def forward(x):
            return mod.norm(x, p, dim)

        def gold(x):
            return torch.linalg.vector_norm(x, p, dim)

        if generated:
            return Case(
                {"x": x},
                ("x",),
                forward,
                gold,
                lambda xs, ys, dy: mod.norm_primal_vjp(dy[0], xs[0], ys[0], p, dim),
                generated_launches=2,
                replay_launches=1,
            )
        return autograd_case(
            {"x": x},
            ("x",),
            forward,
            gold,
            handwritten_launches=2 if op == "norm_max" else 1,
        )
    if op in VECTOR:
        mod = import_module("flag_gems.ops.vector_norm")
        fn = mod.vector_norm_vtc if generated else mod.linalg_vector_norm
        p = {"l2": 2, "l1": 1, "max": float("inf"), "min": -float("inf")}[
            op.split("_")[1]
        ]
        full = op.endswith("_full")
        shape = (19, 73) if config == "tail" else (128, 256)
        x = rand(*shape)
        dim = None if full else 1
        if p == float("inf"):
            # Equal magnitudes, including unequal counts across tiles.
            x = x.clamp(-3.5, 3.5)
            x[:, 0] = 4
            x[::2, -1] = -4
        elif p == -float("inf"):
            x = x.abs() + 0.5
            x[:, 0] = 0.125
            x[::2, -1] = -0.125
        else:
            x[0] = 0
        return autograd_case(
            {"x": x},
            ("x",),
            lambda x: fn(x, p, dim),
            lambda x: torch.linalg.vector_norm(x, p, dim),
            generated_launches=2 if full else 1,
            replay_launches=int(full),
        )
    if op.startswith("special_logsumexp"):
        mod = import_module("flag_gems.ops.special_logsumexp")
        shape = (11, 17, 41) if config == "tail" else (16, 32, 128)
        axis = 1 if op.endswith("non_inner") else -1
        if generated:
            vjp = mod.special_logsumexp_primal_vjp
        else:
            from flag_gems.ops.logsumexp import logsumexp_backward as vjp
        return Case(
            {"x": rand(*shape)},
            ("x",),
            lambda x: mod.special_logsumexp(x, axis),
            lambda x: torch.special.logsumexp(x, axis),
            lambda xs, ys, dy: vjp(dy[0], xs[0], ys[0], axis),
        )
    if op in LSE:
        mod = import_module("flag_gems.ops.logsumexp")
        tail = config == "tail"
        shape, dim = {
            "logsumexp": ((67, 73) if tail else (512, 1024), -1),
            "logsumexp_wide": ((7, 2049) if tail else (32, 4096), 1),
            "logsumexp_non_inner": ((7, 13, 41) if tail else (32, 128, 64), 1),
            "logsumexp_strided": ((517, 11, 7) if tail else (1024, 32, 8), 1),
            "logsumexp_multi": ((7, 11, 13) if tail else (16, 64, 128), (0, 2)),
        }[op]
        fn = mod.logsumexp_vtc if generated else mod.logsumexp
        multi = op == "logsumexp_multi"
        return autograd_case(
            {"x": rand(*shape)},
            ("x",),
            lambda x: fn(x, dim),
            lambda x: torch.logsumexp(x, dim),
            generated_launches=2 if multi else 1,
            replay_launches=int(multi),
        )
    if op in NAN_SUM + NAN_MEAN:
        name, _, kind = op.partition("_")
        m = import_module("flag_gems.ops." + name)
        fn = getattr(m, name + "_vtc" if generated else name)
        oracle = getattr(torch, name)
        tail = config == "tail"
        shape, dim = {
            "inner": ((67, 73) if tail else (512, 1024), -1),
            "non_inner": ((11, 37, 13) if tail else (32, 128, 64), 1),
            "multi": ((37, 9, 13) if tail else (512, 32, 32), (1, 2)),
            "singleton": ((11, 1, 37) if tail else (128, 1, 1024), 1),
            "": ((67, 73) if tail else (32, 1024), None),
            "staged": ((43, 1025) if tail else (512, 1024), None),
        }[kind]
        x = rand(*shape).abs()
        x.view(-1)[::17] = float("nan")
        staged = kind == "staged"
        return autograd_case(
            {"x": x},
            ("x",),
            lambda x: fn(x, dim),
            lambda x: oracle(x, dim),
            generated_launches=2 if staged else 1,
            replay_launches=int(staged),
        )
    if op.startswith("masked_softmax"):
        from flag_gems.ops._masked_softmax import _masked_softmax
        from flag_gems.ops._masked_softmax_backward import _masked_softmax_backward

        b, h, q, k = (2, 3, 17, 73) if config == "tail" else (4, 8, 128, 128)
        x = rand(b, h, q, k)
        dim = -1
        if op == "masked_softmax_batch":
            kind = 1
            mask = rand(b, k) > 0.25
            mask[:, 0] = False
        elif op == "masked_softmax_source":
            kind = 0
            mask = rand(q, k) > 0.25
            mask[:, 0] = False
        else:
            kind = 2
            mask = rand(*x.shape) > 0.25
            dim = 2
            mask.select(dim, 0).zero_()

        def expand(m):
            return (m[:, None, None, :] if kind == 1 else m).expand(x.shape)

        def forward(a, m):
            return _masked_softmax(a, m, dim, kind)

        def gold(a, m):
            return torch.softmax(a.masked_fill(expand(m), -torch.inf), dim)

        if generated:
            from flag_gems.ops._masked_softmax import masked_softmax_primal_vjp

            def backward(xs, ys, dy):
                return masked_softmax_primal_vjp(dy[0], *xs, ys[0], dim, kind)

        else:

            def backward(xs, ys, dy):
                return _masked_softmax_backward(dy[0], ys[0], expand(xs[1]), dim)

        return Case({"x": x, "mask": mask}, ("x",), forward, gold, backward)
    if op == "scaled_softmax":
        from flag_gems.ops.scaled_softmax import (
            scaled_softmax_forward,
            scaled_softmax_backward,
        )

        x = rand(*((1, 2, 11, 72) if config == "tail" else (2, 4, 128, 256)))
        scale = 0.75
        if generated:
            from flag_gems.ops.scaled_softmax import scaled_softmax_primal_vjp

            def backward(xs, ys, dy):
                return scaled_softmax_primal_vjp(dy[0], xs[0], scale)

        else:

            def backward(xs, ys, dy):
                return scaled_softmax_backward(dy[0], ys[0], scale)

        return Case(
            {"x": x},
            ("x",),
            lambda a: scaled_softmax_forward(a, scale),
            lambda a: torch.softmax(a * scale, -1),
            backward,
        )
    if op in AXES:
        name, _, kind = op.partition("_")
        tail = config == "tail"
        dim = 1
        if kind == "multi":
            # Consecutive trailing axes avoid an unrelated input packing launch.
            shape = (37, 9, 13) if tail else (512, 32, 32)
            dim = (1, 2)
        elif kind == "inner":
            shape = (67, 73) if tail else (512, 1024)
        elif kind == "non_inner_vec":
            shape = (3, 7, 1031) if tail else (8, 32, 2048)
        else:
            shape = (11, 37, 13) if tail else (32, 128, 64)
        fn = getattr(import_module("flag_gems.ops." + name), name + "_dim")
        oracle = getattr(torch, name)
        return autograd_case(
            {"x": rand(*shape)}, ("x",), lambda x: fn(x, dim), lambda x: oracle(x, dim)
        )
    if op in ("sum", "mean"):
        shape = (67, 73) if config == "tail" else (512, 1024)
        x = rand(*shape).abs()
        forward = getattr(import_module("flag_gems.ops." + op), op)
        return autograd_case(
            {"x": x}, ("x",), forward, getattr(torch, op), generated_launches=2
        )
    inner = "non_inner" not in op
    op_name = "log_softmax" if op.startswith("log_") else "softmax"
    module = import_module("flag_gems.ops." + op_name)
    if inner:
        shape = (67, 73) if config == "tail" else (512, 1024)
    else:
        shape = (11, 37, 13) if config == "tail" else (32, 128, 64)
    x = rand(*shape)
    x[0].zero_()
    forward = getattr(module, op_name)
    oracle = getattr(torch, op_name)
    if generated:
        reverse = getattr(module, op + "_vjp")

        def backward(xs, ys, dy):
            return reverse(dy[0], xs[0], ys[0], 1)

    else:
        reverse = getattr(module, op_name + "_backward")

        def backward(xs, ys, dy):
            return reverse(dy[0], ys[0], 1, x.dtype)

    return Case(
        {"x": x}, ("x",), lambda x: forward(x, 1), lambda x: oracle(x, 1), backward
    )
