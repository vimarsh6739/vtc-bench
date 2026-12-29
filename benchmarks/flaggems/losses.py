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
        return Case(
            {"scores": x, "labels": labels, "weights": w},
            ("scores",),
            lambda a, b, c: fg.multi_margin_loss(a, b, p, 1.0, c, reduce),
            lambda a, b, c: F.multi_margin_loss(
                a, b, p, 1.0, c, reduction="mean" if mean else "none"
            ),
            lambda xs, ys, dy: fg.multi_margin_loss_backward(
                dy[0], xs[0], xs[1], p, 1.0, xs[2], reduce
            ),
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
