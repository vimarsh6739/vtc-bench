"""Distances expose two distinct condensed-pair implementations."""

if __package__:
    from .contracts import Case, autograd_case
else:
    from contracts import Case, autograd_case

POWERS = {"pdist": 2.0, "pdist_l1": 1.0, "pdist_general": 1.5}
OPS = (
    "euclidean_dist",
    "euclidean_dist_wide",
    "cdist",
    *POWERS,
    *("aten_" + name for name in POWERS),
)


def make(op, config, rand, generated):
    import torch
    import flag_gems as fg

    tail = config == "tail"
    n, m = (19, 79) if tail else (64, 256)
    if op.startswith("euclidean_dist"):
        if op.endswith("wide"):
            b, n, m, d = (1, 5, 7, 1051) if tail else (2, 8, 16, 2048)
        else:
            b, n, m, d = (2, 19, 23, 79) if tail else (2, 64, 64, 256)
        inputs = {"left": rand(b, n, d), "right": rand(b, m, d)}

        def reference(a, b):
            return torch.cdist(a, b, compute_mode="donot_use_mm_for_euclid_dist")

        if generated:
            return autograd_case(inputs, tuple(inputs), fg._euclidean_dist, reference)
        return Case(
            inputs,
            tuple(inputs),
            fg._euclidean_dist,
            reference,
            lambda xs, ys, dy: fg.euclidean_dist_backward(dy[0], *xs),
            handwritten_launches=2,
        )

    if op == "cdist":
        a, b = rand(2, n, m), rand(2, n + 4, m)
        b[:, 0] = a[:, 1]
        return Case(
            {"x": a, "other": b},
            ("x",),
            lambda x, b: fg._cdist_forward(x, b, 2.0, None),
            lambda x, b: torch.cdist(
                x, b, p=2.0, compute_mode="donot_use_mm_for_euclid_dist"
            ),
            lambda xs, ys, dy: fg._cdist_backward(dy[0], *xs, 2.0, ys[0]),
        )
    p = POWERS[op.removeprefix("aten_")]
    x = rand(n, m)
    x[1] = x[0]
    x[2, 0] = x[3, 0]

    def oracle(x):
        return torch.pdist(x, p=p)

    if op.startswith("aten_"):
        return Case(
            {"x": x},
            ("x",),
            lambda x: fg._pdist_forward(x, p),
            oracle,
            lambda xs, ys, dy: fg._pdist_backward(dy[0], xs[0], p, ys[0]),
        )
    return autograd_case({"x": x}, ("x",), lambda x: fg.pdist(x, p), oracle)
