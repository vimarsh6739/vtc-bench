"""Individual scores and complete loss reductions have different scopes."""

if __package__:
    from .contracts import Case
else:
    from contracts import Case

BCE = ("bce", "bce_weight", "bce_sum", "bce_weight_sum")
OPS = (*BCE, "mse", "mse_mean", "smooth_l1", "smooth_l1_mean", "soft_margin")


def make(op, config, rand, generated):
    import flag_gems as fg
    import torch.nn.functional as F

    shape = (67, 73) if config == "tail" else (512, 1024)
    x = rand(*shape)
    target = rand(*shape)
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
