"""Renorm by rows, the full norm/scale composition and two in-place routes."""

from importlib import import_module

if __package__:
    from .compat import explicit_tuples
    from .contracts import Case
else:
    from compat import explicit_tuples
    from contracts import Case

OPS = (
    "renorm_norms",
    "renorm_norms_l1",
    "renorm_norms_cubic",
    "renorm_scale",
    "renorm_scale_l1",
    "renorm_scale_cubic",
    "renorm_last",
    "renorm_last_l1",
    "renorm_last_cubic",
    "renorm_tile",
    "renorm_tile_l1",
    "renorm_tile_cubic",
)


def make(op, config, rand, generated):
    import torch
    import triton

    kind = op.split("_")[1]
    p = 1.0 if op.endswith("_l1") else 3.0 if op.endswith("_cubic") else 2.0
    cap = 2.0
    tail = config == "tail"
    shape, dim = {
        "norms": ((37, 167) if tail else (256, 512), 0),
        "scale": ((3, 41, 67) if tail else (4, 256, 128), 1),
        "last": ((19, 137) if tail else (32, 512), 1),
        "tile": ((3, 23, 71) if tail else (4, 128, 128), 1),
    }[kind]
    x = rand(*shape)
    x.select(dim, 0).zero_()
    x.select(dim, 1).mul_(0.001)
    x[..., 3] = 0
    m = import_module("flag_gems.ops.renorm")
    if kind == "norms":

        def forward(t):
            out = t.new_empty((len(t),))
            block = min(triton.next_power_of_2(shape[-1]), 128)
            m.renorm_kernel_norms[(len(t),)](t, out, *shape, p, BLOCK_SIZE=block)
            return out

        def backward(xs, ys, dy):
            if generated:
                return m.row_norms_vjp(dy[0], xs[0], ys[0], p)
            from flag_gems.ops.vector_norm import linalg_vector_norm_backward

            return linalg_vector_norm_backward(dy[0], xs[0], ys[0], p, (1,))

        return Case(
            dict(x=x),
            ("x",),
            forward,
            lambda t: torch.linalg.vector_norm(t, p, dim=1),
            backward,
        )
    update = import_module("flag_gems.ops.renorm_")
    chain = kind == "scale"
    if generated:
        fn = m.renorm_backward if chain else update.inplace_vjp
    else:
        fn = explicit_tuples(m.renorm_backward, "renorm_backward_kernel")

    def forward(t):
        return (
            m.renorm(t, p, dim, cap)
            if chain
            else update.renorm_(t.clone(), p, dim, cap)
        )

    return Case(
        dict(x=x),
        ("x",),
        forward,
        lambda t: torch.renorm(t, p, dim, cap),
        lambda xs, ys, dy: fn(dy[0], xs[0], p, dim, cap),
        generated_launches=2 if chain else 1,
        replay_launches=int(chain),
    )
