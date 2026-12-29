"""Renormalize selected embedding rows with a populated weight shadow."""

from importlib import import_module

if __package__:
    from .contracts import Case
else:
    from contracts import Case
OPS = ("embedding_renorm_row", "embedding_renorm_duplicate", "embedding_renorm_flags")


def make(op, config, rand, generated):
    import torch
    import triton

    fg = import_module("flag_gems.ops.embedding_renorm_")
    b = import_module("flag_gems.ops.embedding_renorm_backward")
    row = op.endswith("_row")
    large = op.endswith("_flags")
    if large:
        v, d, count = (1031, 253, 4091) if config == "tail" else (4096, 256, 8192)
    else:
        v, d, count = (67, 73, 59) if config == "tail" else (512, 256, 1024)
    x = rand(v, d)
    x[0] = 0.0
    x[1] *= 0.001
    x[:, 2] = 0.0
    ids = torch.arange(v) if row else torch.randint(0, v - 2, (count,))
    if not row:
        ids[:6] = ids.new_tensor([1, 0, 2, 3, 0, 3])
    cap = 2.0
    p = 3.0 if op.endswith("_duplicate") else 2.0

    def oracle(a, i):
        selected = torch.zeros(len(a), dtype=torch.bool)
        selected[i] = True
        n = torch.linalg.vector_norm(a, p, dim=1)
        return a * torch.where(selected & (n > cap), cap / (n + 1.0e-7), 1.0)[:, None]

    def forward(a, i):
        return fg.embedding_renorm_(a.clone(), i, cap, p)

    def backward(xs, ys, dy):
        a, i = xs
        if not row:
            return b.embedding_renorm_backward(dy[0], a, i, cap, p)
        if generated:
            return b.sorted_vjp(dy[0], a, i, cap, p)
        block = triton.next_power_of_2(d)
        out = torch.empty_like(a)
        b._renorm_bwd_row[(v,)](
            a,
            dy[0],
            out,
            i,
            d,
            cap,
            p,
            BLOCK_D=block,
            IS_P2=p == 2.0,
            IS_FP64=False,
            num_warps=max(1, min(4, block // 64)),
        )
        return out

    return Case(
        dict(weight=x, indices=ids),
        ("weight",),
        forward,
        oracle,
        backward,
        handwritten_launches=1 if row else 3 if large else 2,
        kernel_scope=row,
    )
