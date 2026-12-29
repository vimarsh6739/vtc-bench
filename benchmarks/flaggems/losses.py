"""Individual scores and complete loss reductions have different scopes."""

if __package__:
    from .contracts import Case, autograd_case
else:
    from contracts import Case, autograd_case

BCE = ("bce", "bce_weight", "bce_sum", "bce_weight_sum")
LOGITS = ("bce_logits", "bce_logits_weight", "bce_logits_pos", "bce_logits_both")
CE = (
    "cross_entropy",
    "cross_entropy_smooth",
    "cross_entropy_prob",
    "cross_entropy_mean",
)
NLL = ("nll", "nll_spatial", "nll_nd", "nll2d", "nll2d_mean")
OPS = (
    "ml_forward",
    "ml_rows",
    "ml_forward_mean",
    "ml_tiles",
    "ml_forward_tiles",
    "ml_forward_classes",
    *NLL,
    *CE,
    "multilabel_margin",
    "multilabel_margin_split",
    "multilabel_margin_mean",
    "multi_margin",
    "multi_margin_mean",
    "margin_ranking",
    *LOGITS,
    *BCE,
    "mse",
    "mse_mean",
    "smooth_l1",
    "smooth_l1_mean",
    "soft_margin",
)


def make(op, config, rand, generated):
    import flag_gems as fg
    import torch
    import torch.nn.functional as F

    shape = (67, 73) if config == "tail" else (512, 1024)
    x = rand(*shape)
    target = rand(*shape)
    if op.startswith("ml_"):
        return _membership_loss(op, config, rand, generated)
    if op.startswith("multilabel_margin"):
        mean = op.endswith("mean")
        split = op.endswith("split")
        rows = (7 if split else 37) if config == "tail" else (32 if split else 512)
        classes = (
            (2049 if split else 131 if mean else 37)
            if config == "tail"
            else (4096 if split else 512)
        )
        x = rand(rows, classes).mul(4).round().div(4)
        labels = torch.full((rows, classes), -1, dtype=torch.long)
        labels[:, :4] = torch.randint(classes, (rows, 4))
        labels[::4, 1:] = -1
        labels[1::4, 1] = labels[1::4, 0]
        labels[2::4, 0] = -1
        return autograd_case(
            {"scores": x, "labels": labels},
            ("scores",),
            lambda a, b: fg.multilabel_margin_loss(a, b, int(mean)),
            lambda a, b: F.multilabel_margin_loss(
                a, b, reduction="mean" if mean else "none"
            ),
            handwritten_launches=2,
            generated_launches=3 if mean else 2 if split else 1,
        )

    if op in ("multi_margin", "multi_margin_mean"):
        # Quantized coordinates include zeros on the hinge in all precisions.
        x = x.mul(4).round().div(4)
        labels = torch.randint(shape[1], (shape[0],))
        w = rand(shape[1]).abs() + 0.25
        mean = op == "multi_margin_mean"
        p, reduce = (2, 1) if mean else (1, 0)

        def pullback(xs, ys, dy):
            if generated:
                return fg.multi_margin_loss_backward(
                    dy[0], xs[0], xs[1], p, 1.0, xs[2], reduce
                )
            # A vector zero and the target reduction both write the
            # target slot. A single warp orders those two stores.
            from importlib import import_module

            m = import_module("flag_gems.ops.multi_margin_loss")
            a, t, w = xs
            n, c = a.shape
            grad = torch.empty_like(a)
            m._multi_margin_loss_backward_kernel[(min(n, m._MAX_GRID_SIZE),)](
                dy[0],
                a,
                t,
                w,
                grad,
                n,
                c,
                1.0,
                P=p,
                REDUCTION=reduce,
                HAS_WEIGHT=True,
                USE_DEVICE_ASSERT=m._USE_DEVICE_ASSERT,
                BLOCK_C=m._block_c(c),
                num_warps=1,
            )
            return grad

        return Case(
            {"scores": x, "labels": labels, "weights": w},
            ("scores",),
            lambda a, b, c: fg.multi_margin_loss(a, b, p, 1.0, c, reduce),
            lambda a, b, c: F.multi_margin_loss(
                a, b, p, 1.0, c, reduction="mean" if mean else "none"
            ),
            pullback,
            generated_launches=2 if mean else 1,
        )

    if op in CE:
        shape = (3, 37, 11) if config == "tail" else (8, 1024, 32)
        scores = rand(*shape)
        weight = rand(shape[1]).sigmoid() + 0.25
        mean = op == "cross_entropy_mean"
        probs = op == "cross_entropy_prob" or mean
        if probs:
            labels = rand(*shape).float().softmax(1).to(scores.dtype)
        else:
            labels = torch.randint(shape[1], (shape[0], shape[2]))
            # The unmodified nonsmoothed primal loads its target logit
            # even for ignored positions. Keep that index in range.
            labels[0, 0] = 2
        opts = dict(
            ignore_index=-100 if probs else 2,
            reduction="mean" if mean else "none",
            label_smoothing=0.0 if op == "cross_entropy" else 0.25,
        )
        return autograd_case(
            {"x": scores, "target": labels, "weight": weight},
            ("x",),
            lambda *a: fg.cross_entropy_loss(*a, **opts),
            lambda *a: F.cross_entropy(*a, **opts),
            generated_launches=2 if mean else 1,
        )
    if op in NLL:
        from flag_gems.ops import nllloss
        from importlib import import_module

        tail = config == "tail"
        if op == "nll":
            shape = (139, 23) if tail else (1024, 128)
        elif op == "nll_nd":
            shape = (5, 11, 29) if tail else (32, 64, 1024)
        else:
            shape = (5, 11, 13, 19) if tail else (16, 64, 32, 32)
        scores = rand(*shape).float().log_softmax(1).to(x.dtype)
        labels = torch.randint(shape[1], (shape[0], *shape[2:]))
        labels.view(-1)[::7] = -100
        weight = rand(shape[1]).sigmoid() + 0.25
        inputs = {"x": scores, "target": labels, "weight": weight}
        mean = op == "nll2d_mean"

        def oracle(x, t, w):
            return F.nll_loss(x, t, w, reduction="mean" if mean else "none")

        if op in ("nll2d", "nll2d_mean"):
            return autograd_case(
                inputs,
                ("x",),
                lambda *a: fg.nll_loss2d(*a, int(mean), -100),
                oracle,
                generated_launches=2 if mean else 1,
                replay_launches=int(mean),
            )
        if op == "nll_nd":
            mod = import_module("flag_gems.ops.nll_loss_nd")
            forward = mod.nll_loss_nd_forward
            hand = mod.nll_loss_nd_backward
            if generated:
                vjp = mod.nll_nd_unreduced_vjp
        else:
            spatial = op == "nll_spatial"
            forward = (
                nllloss.nll_loss2d_forward if spatial else nllloss.nll_loss_forward
            )
            hand = nllloss.nll_loss2d_backward if spatial else nllloss.nll_loss_backward
            if generated:
                vjp = nllloss.nll_unreduced_vjp

        def backward(xs, ys, dy):
            if generated:
                return vjp(dy[0], *xs, -100)
            return hand(dy[0], *xs, 0, -100, None)

        # total_weight is uninitialized and unused for reduction=none.
        return Case(
            inputs, ("x",), lambda *a: forward(*a, 0, -100)[0], oracle, backward
        )
    if op == "margin_ranking":
        # A quarter grid and an odd eighth margin avoid the known
        # disagreement between the frozen kernel and ATen at equality.
        labels = rand(*shape).sign()
        labels[labels == 0] = 1
        a, b = ((v * 4).round() / 4 for v in (x, target))
        options = dict(margin=0.375, reduction="none")
        return autograd_case(
            {"a": a, "b": b, "labels": labels},
            ("a", "b"),
            lambda *args: fg.margin_ranking_loss(*args, **options),
            lambda *args: F.margin_ranking_loss(*args, **options),
        )
    if op in LOGITS:
        x[0, 0] = 0
        args = {"x": x, "target": target.sigmoid()}
        if op.endswith(("weight", "both")):
            args["weight"] = rand(*shape).sigmoid()
        if op.endswith(("pos", "both")):
            args["pos_weight"] = rand(*shape).sigmoid() + 0.5

        def kwargs(tensors):
            return dict(zip(tuple(args)[2:], tensors))

        return autograd_case(
            args,
            ("x", "target"),
            lambda x, t, *ws: fg.binary_cross_entropy_with_logits(
                x, t, **kwargs(ws), reduction=0
            ),
            lambda x, t, *ws: F.binary_cross_entropy_with_logits(
                x, t, **kwargs(ws), reduction="none"
            ),
        )

    if op in BCE:
        from importlib import import_module

        mod = import_module("flag_gems.ops.binary_cross_entropy")
        weighted = "weight" in op
        reduced = op.endswith("_sum")
        weight = rand(*shape).sigmoid() if weighted else None
        args = {"x": 0.125 + 0.75 * x.sigmoid(), "target": target.sigmoid()}
        if weighted:
            args["weight"] = weight

        def forward(x, t, w=None):
            return fg.binary_cross_entropy(x, t, w, 2 if reduced else 0)

        def oracle(x, t, w=None):
            return F.binary_cross_entropy(
                x, t, w, reduction="sum" if reduced else "none"
            )

        def pullback(xs, ys, dy):
            if generated:
                return getattr(mod, op + "_vjp")(dy[0], *xs)
            return fg.binary_cross_entropy_backward(
                dy[0], *xs, reduction=2 if reduced else 0
            )

        return Case(args, ("x",), forward, oracle, pullback)

    if op == "soft_margin":
        target = target.sign()
    x[0, 0] = 0.0
    x[0, 1] = target[0, 1]
    reduced = op.endswith("_mean")
    name = op.removesuffix("_mean") + "_loss"
    opts = {"beta": 0.75} if name == "smooth_l1_loss" else {}
    forward = getattr(fg, name)
    backward = getattr(fg, name + "_backward")
    if generated and name == "smooth_l1_loss":
        from flag_gems.ops.smooth_l1_loss import smooth_l1_primal_vjp

        backward = smooth_l1_primal_vjp
    reference = getattr(F, name)
    reduction = int(reduced)
    return Case(
        {"x": x, "target": target},
        ("x",),
        lambda *xs: forward(*xs, reduction, **opts),
        lambda *xs: reference(*xs, reduction="mean" if reduced else "none", **opts),
        lambda xs, ys, dy: backward(dy[0], *xs, reduction, **opts),
        generated_launches=2 if reduced else 1,
    )


def _membership_loss(op, config, rand, generated):
    from importlib import import_module
    import torch
    import triton

    mod = import_module("flag_gems.ops.multilabel_margin_loss_forward")
    tail = config == "tail"
    if op in ("ml_rows", "ml_tiles"):
        tiled = op == "ml_tiles"
        x = rand(7 if tail else 64, 1024) if tiled else rand(517 if tail else 1024)
        n = x.shape[-1]

        def fold(t):
            if tiled:
                out = t.new_empty((t.shape[0],))
                mod._reduce_tiled_rows_kernel[(t.shape[0],)](
                    t, out, t.shape[0], n, n, 1.0, False, False, 256
                )
            else:
                out = t.new_empty(())
                mod._reduce_rows_kernel[(1,)](t, out, n, float(n), False, 256)
            return out

        def reverse(xs, ys, dy):
            if generated:
                if tiled:
                    return (mod._tiles_vjp(dy[0], x.shape[0], n, n, x.dtype),)
                return (mod._rows_vjp(dy[0], n, n, x.dtype),)
            from flag_gems.ops.mean import mean_backward

            return (mean_backward(dy[0], x.shape, x.dtype, [1] if tiled else None),)

        return Case(
            dict(partials=x), ("partials",), fold, lambda a: a.mean(-1), reverse
        )
    by_class = op == "ml_forward_classes"
    tiled = by_class or op == "ml_forward_tiles"
    mean = op == "ml_forward_mean"
    n = (257 if tail else 1024) if tiled else (131 if tail else 256)
    rows = 7 if tail else (16 if tiled else 64)
    x = rand(rows, n).mul(4).round().div(4)
    labels = torch.full((rows, n), -1, dtype=torch.long)
    labels[:, :5] = torch.randint(n, (rows, 5))
    labels[::4, 1:] = -1
    labels[1::4, 1] = labels[1::4, 0]
    labels[2::4, 0] = -1

    def oracle(a, b):
        return torch.ops.aten.multilabel_margin_loss_forward(a, b, int(mean))

    casts = (
        ("_copy_kernel_kernel_rank_2", "_copy_kernel_kernel_rank_" + str(int(not mean)))
        if x.dtype != torch.float32
        else ()
    )
    post = ("_copy_kernel_kernel_rank_2",) if casts else ()
    build = ("_build_is_target_kernel",) if tiled else ()
    args = dict(x=x, labels=labels)
    if not by_class:
        return autograd_case(
            args,
            ("x",),
            lambda a, b: mod.multilabel_margin_loss_forward(a, b, int(mean)),
            oracle,
            generated_launches=1 + int(mean or tiled),
            preprocess=casts + build,
            postprocess=post,
        )
    # This generic definition normally dispatches on Ascend. Supply
    # independently prepared public membership and prefix lengths so
    # both arms can exercise the same definition directly on CUDA.
    args["membership"] = oracle(x.double(), labels)[1].to(x.dtype)
    args["lengths"] = labels.eq(-1).long().argmax(1)
    classes = triton.cdiv(n, mod._LOSS_CLASS_BLOCK)

    def classes_forward(a, b, mask, length):
        mid = a.new_empty((rows, classes), dtype=torch.float32)
        out = a.new_empty((rows,))
        mod._class_tiled_loss_kernel[(rows * classes,)](
            a,
            b,
            mask,
            length,
            mid,
            n,
            classes,
            rows * classes,
            False,
            mod._LOSS_CLASS_BLOCK,
            mod._BACKEND_LOSS_TARGET_BLOCK,
        )
        mod._reduce_tiled_rows_kernel[(rows,)](
            mid, out, rows, classes, n, 1.0, False, False, 256
        )
        return out

    def class_reverse(xs, ys, dy):
        a, b, mask, _ = xs
        if generated:
            return (
                mod._partial_loss_vjp(dy[0], a, b, mask, torch.float32, by_class=True),
            )
        return (mod.multilabel_margin_loss_forward_backward(dy[0], a, b, 0, mask),)

    return Case(
        args,
        ("x",),
        classes_forward,
        lambda a, b, *_: oracle(a, b)[0],
        class_reverse,
        generated_launches=2,
        preprocess=build,
    )
