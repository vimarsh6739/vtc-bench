"""Matrix operations with direct backward entry points."""

if __package__:
    from .contracts import Case
else:
    from contracts import Case

OPS = ("addbmm", "mv", "addmv", "addmm")


def make(op, config, rand, generated):
    import flag_gems as fg
    import torch

    rows, cols = (67, 73) if config == "tail" else (512, 1024)
    if op == "mv":
        return Case(
            {"a": rand(rows, cols), "v": rand(cols)},
            ("a", "v"),
            fg.mv,
            torch.mv,
            lambda xs, ys, dy: fg.mv_backward(dy[0], *xs),
        )

    if op == "addmv":
        params = dict(alpha=0.75, beta=-0.5)
        return Case(
            {"bias": rand(rows), "a": rand(rows, cols), "v": rand(cols)},
            ("bias", "a", "v"),
            lambda *x: fg.addmv(*x, **params),
            lambda *x: torch.addmv(*x, **params),
            lambda xs, ys, dy: fg.addmv_backward(dy[0], *xs[1:], **params),
        )

    if op == "addmm":
        k = 43 if config == "tail" else 256
        params = dict(alpha=0.75, beta=-0.5)
        return Case(
            {"bias": rand(rows, cols), "a": rand(rows, k), "b": rand(k, cols)},
            ("bias", "a", "b"),
            lambda *x: fg.addmm(*x, **params),
            lambda *x: torch.addmm(*x, **params),
            lambda xs, ys, dy: fg.addmm_backward(dy[0], *xs[1:], **params),
        )
    if op == "addbmm":
        b, m, n, k = (2, 31, 17, 29) if config == "tail" else (4, 128, 128, 128)
        params = dict(alpha=0.75, beta=-0.5)
        return Case(
            {"bias": rand(m, n), "a": rand(b, m, k), "b": rand(b, k, n)},
            ("bias", "a", "b"),
            lambda *x: fg.addbmm(*x, **params),
            lambda *x: torch.addbmm(*x, **params),
            lambda xs, ys, dy: fg.addbmm_backward(dy[0], *xs[1:], **params),
        )
    raise KeyError(op)
