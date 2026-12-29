"""Diagonal reads, writes, strided pointwise views and copy operations."""

if __package__:
    from .contracts import Case, autograd_case
else:
    from contracts import Case, autograd_case

OPS = (
    "diag_vector",
    "diag_matrix",
    "diag_embed",
    "diag_embed_view",
    "diagonal_copy",
    "diagonal_scatter",
    "diagflat_tile",
    "diagflat_scatter",
    "diagflat_fill",
    "diagflat_complex",
    "reshape_as",
    "to_copy",
)


def make(op, config, rand, generated):
    from importlib import import_module
    import torch

    tail = config == "tail"
    if op == "to_copy":
        x = rand(67, 73) if tail else rand(512, 1024)
        target = torch.float64 if x.dtype == torch.float32 else torch.float32
        module = import_module("flag_gems.ops.to")

        def forward(x):
            return module.to_copy(x, dtype=target)

        return autograd_case({"x": x}, ("x",), forward, lambda x: x.clone())

    if op == "reshape_as":
        x = rand(3, 67, 73) if tail else rand(4, 128, 256)
        x = x.transpose(-1, -2)
        shape = (x.shape[0], x.shape[1] * x.shape[2])
        mod = import_module("flag_gems.ops.reshape_as")
        fn = mod.reshape_as_vtc if generated else mod.reshape_as

        def forward(x):
            return fn(x, x.new_empty(shape))

        return autograd_case({"x": x}, ("x",), forward, lambda x: x.reshape(shape))

    if op in ("diag_vector", "diag_matrix"):
        mod = import_module("flag_gems.ops.diag")
        vector = op == "diag_vector"
        k = 2 if vector else -2
        n = 127 if tail else 512
        x = rand(n - 2) if vector else rand(n, n)

        def backward(xs, ys, dy):
            if not generated:
                return mod.diag(dy[0], k)
            if vector:
                return mod.diag_vector_vjp(dy[0], k)
            return mod.diag_matrix_vjp(dy[0], x.shape, k)

        return Case(
            {"x": x},
            ("x",),
            lambda x: mod.diag(x, k),
            lambda x: torch.diag(x, k),
            backward,
        )

    if op in ("diag_embed", "diag_embed_view"):
        mod = import_module("flag_gems.ops.diag_embed")
        fn = mod.diag_embed_vtc if generated else mod.diag_embed
        if op.endswith("_view"):
            x = rand(5, 917) if tail else rand(5, 1024)
            geometry = (-2, 2, 1)
        else:
            x = rand(3, 7, 15) if tail else rand(8, 8, 64)
            geometry = (-2, 3, 1)
        return autograd_case(
            {"x": x},
            ("x",),
            lambda x: fn(x, *geometry),
            lambda x: torch.diag_embed(x, *geometry),
            capture_graph=False,
        )
    if op == "diagonal_copy":
        x = rand(7, 37, 53) if tail else rand(16, 128, 128)
        geometry = (-3, 2, 1)
        mod = import_module("flag_gems.ops.diagonal_copy")

        def backward(xs, ys, dy):
            if generated:
                return mod.diagonal_copy_vjp(dy[0], x.shape, *geometry)
            return import_module("flag_gems.ops.diagonal").diagonal_backward(
                dy[0], x.shape, *geometry
            )

        return Case(
            {"x": x},
            ("x",),
            lambda x: mod.diagonal_copy(x, *geometry),
            lambda x: torch.diagonal(x, *geometry).clone(),
            backward,
        )
    if op == "diagonal_scatter":
        x = rand(13, 5, 41) if tail else rand(64, 128, 128)
        geometry = (-3, 2, 0)
        src = rand(*x.diagonal(*geometry).shape)
        mod = import_module("flag_gems.ops.diagonal_scatter")
        fn = mod.diagonal_scatter_vtc if generated else mod.diagonal_scatter
        return autograd_case(
            {"x": x, "src": src},
            ("x", "src"),
            lambda x, src: fn(x, src, *geometry),
            lambda x, src: torch.diagonal_scatter(x, src, *geometry),
            handwritten_launches=2,
        )
    if op.startswith("diagflat_"):
        mod = import_module("flag_gems.ops.diagflat")
        fn = mod.diagflat_vtc if generated else mod.run
        if op == "diagflat_tile":
            n, k = (95, 2) if tail else (512, 0)
        elif op == "diagflat_scatter":
            n, k = (37, -3) if tail else (125, -3)
        elif op == "diagflat_fill":
            n, k = (403, -3) if tail else (1021, -3)
        else:
            n, k = (119, -2) if tail else (512, 0)
        if op == "diagflat_complex":

            def apply(func, x):
                return torch.view_as_real(func(torch.view_as_complex(x), k))

            return autograd_case(
                {"x": rand(n, 2)},
                ("x",),
                lambda x: apply(fn, x),
                lambda x: apply(torch.diagflat, x),
            )
        return autograd_case(
            {"x": rand(n)}, ("x",), lambda x: fn(x, k), lambda x: torch.diagflat(x, k)
        )
    raise KeyError(op)
