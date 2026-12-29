"""Prefix counts, masked selections and writes with partial source usage."""

if __package__:
    from .contracts import Case
else:
    from contracts import Case

OPS = (
    "masked_fill",
    "masked_fill_tensor",
    "masked_fill_complex",
    "masked_fill_complex_tensor",
    "masked_select",
    "masked_select_rows",
    "masked_select_prefix",
    "masked_select_scan",
    "masked_scatter",
    "masked_scatter_rows",
    "masked_scatter_checked",
    "masked_scatter_checked_rows",
    "masked_scatter_small",
    "masked_scatter_sparse",
    "masked_scatter_pair",
)


def make(op, config, rand, generated):
    from importlib import import_module
    import torch

    tail = config == "tail"
    if op.startswith("masked_select"):
        n = {
            "masked_select": (3449, 4096),
            "masked_select_rows": (16971, 32768),
            "masked_select_prefix": (66049, 131072),
            "masked_select_scan": (1048579, 1048576),
        }[op][not tail]
        mask = rand(n) > 0.19
        mod = import_module("flag_gems.ops.masked_select")
        if generated:
            vjp = mod.masked_select_vjp
        else:
            vjp = import_module(
                "flag_gems.ops.masked_select_backward"
            ).masked_select_backward
        return Case(
            {"x": rand(n), "mask": mask},
            ("x",),
            mod.masked_select,
            torch.masked_select,
            lambda xs, ys, dy: vjp(dy[0], *xs),
            handwritten_launches=3 if op == "masked_select_scan" else 1,
            replay_launches=int(n > 4096),
            capture_graph=False,
        )
    if op.startswith("masked_scatter"):
        checked = op.startswith("masked_scatter_checked")
        mod = import_module(
            "flag_gems.runtime.backend._nvidia.ops.masked_scatter"
            if checked
            else "flag_gems.ops.masked_scatter"
        )
        small = op in (
            "masked_scatter_checked",
            "masked_scatter",
            "masked_scatter_small",
            "masked_scatter_pair",
        )
        n = (3389 if tail else 4096) if small else (49313 if tail else 65536)
        sparse = op in (
            "masked_scatter_small",
            "masked_scatter_sparse",
            "masked_scatter_pair",
        )
        mask = rand(n) > 0.5
        k = n // 2 if sparse or checked else n
        if mask.sum().item() > k:
            raise ValueError("Mask exceeds source length")
        args = {"x": rand(n), "mask": mask, "source": rand(k)}
        both = not sparse or op == "masked_scatter_pair"

        def backward(xs, ys, dy):
            x, m, s = xs
            if generated:
                dx, ds = mod.masked_scatter_vjp(dy[0], x, m, s, (both, True))
            else:
                if both:
                    dx = import_module("flag_gems.ops.masked_fill").masked_fill(
                        dy[0], m, 0
                    )
                ds = import_module(
                    "flag_gems.ops.masked_scatter_backward"
                ).masked_scatter_backward(dy[0], m, s.shape)
            return (dx, ds) if both else ds

        return Case(
            args,
            ("x", "source") if both else ("source",),
            mod.masked_scatter,
            torch.masked_scatter,
            backward,
            handwritten_launches=3 if both else 2,
            generated_launches=2 if op == "masked_scatter_pair" else 1,
            replay_launches=0 if small else 2,
        )
    if op.startswith("masked_fill"):
        mod = import_module("flag_gems.ops.masked_fill")
        parts = "complex" in op
        shape = (67, 73) if tail else (512, 1024)
        x = rand(*shape, 2) if parts else rand(*shape)
        args = {"x": x, "mask": rand(*shape) > 0.2}
        if op.endswith("_tensor"):
            args["value"] = rand(2) if parts else rand()

        def as_value(x):
            return torch.view_as_complex(x) if parts else x

        def unpack(x, m, v=None):
            scalar = complex(-1.25, 0.375) if parts else -1.25
            return as_value(x), m, scalar if v is None else as_value(v)

        def output(y):
            return torch.view_as_real(y) if parts else y

        def backward(xs, ys, dy):
            if generated:
                grad = mod.masked_fill_vjp(as_value(dy[0]), *unpack(*xs))
            else:
                grad = mod.masked_fill(as_value(dy[0]), xs[1], 0)
            return output(grad)

        return Case(
            args,
            ("x",),
            lambda *xs: output(mod.masked_fill(*unpack(*xs))),
            lambda *xs: output(torch.masked_fill(*unpack(*xs))),
            backward,
        )
    raise KeyError(op)
