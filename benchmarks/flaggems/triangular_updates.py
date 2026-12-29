"""In-place triangular updates on dense batches and their transposes."""

from importlib import import_module

if __package__:
    from .contracts import Case
else:
    from contracts import Case

OPS = ("tril_inplace_tile", "tril_inplace_strided_tile", "tril_inplace_strided_flat")


def make(op, config, rand, generated):
    import torch

    m = import_module("flag_gems.ops.tril")
    layout = op.removeprefix("tril_inplace_")
    x = rand(2, 3, 73, 129) if config == "tail" else rand(4, 4, 128, 256)
    d = -3 if config == "tail" else 21
    if layout != "tile":
        x = x.transpose(-1, -2)

    def forward(x):
        z = x.clone()
        if layout == "tile":
            return m._launch_tril_inplace_contiguous(z, d)
        if layout == "strided_tile" and not m._STRIDED_INPLACE_FLAT:
            return m._launch_tril_inplace_strided(z, d)
        # Explicit CUDA instance of the flat strided traversal.
        if layout != "strided_flat":
            raise RuntimeError("The tiled strided route is disabled on this device")
        import triton

        n = z.numel()
        shape = (*z.shape[:-2], 1, 1, 1, 1)
        strides = (*z.stride()[:-2], 0, 0, 0, 0)
        m._tril_inplace_zero_strided_flat_kernel[(triton.cdiv(n, 256),)](
            z,
            n,
            d,
            *z.shape[-2:],
            *shape,
            *strides,
            *z.stride()[-2:],
            BLOCK_SIZE=256,
            num_warps=4,
            num_stages=2,
        )
        return z

    def backward(xs, ys, dy):
        if generated:
            return m.inplace_vjp(dy[0], xs[0], d, layout=layout)
        from flag_gems.ops.tril_backward import tril_backward

        return tril_backward(dy[0], None, d)

    return Case(dict(x=x), ("x",), forward, lambda x: torch.tril(x, d), backward)
