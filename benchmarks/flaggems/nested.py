"""Legacy and jagged packed values with zero-length components."""

if __package__:
    from .contracts import autograd_case
else:
    from contracts import autograd_case

OPS = ("nested_contig", "nested_box", "nested_mask", "nested_jagged")


def make(op, config, rand, generated):
    from importlib import import_module
    import torch

    tail = config == "tail"
    b, l, d = (7, 41, 37) if tail else (16, 128, 64)
    lengths = torch.tensor([0, l, l // 2, 7, 1, l - 2, l // 3] * (b // 7 + 1))[:b]
    if op == "nested_jagged":
        from torch.nested._internal.nested_tensor import _nt_view_dummy

        dummy = _nt_view_dummy()
        vals = lengths.tolist()
        idx = torch.tensor([0, *lengths.cumsum(0).tolist()])
        total = int(idx[-1])
        fn = import_module(
            "flag_gems.ops._nested_from_padded_tensor"
        )._nested_from_padded_tensor

        def forward(x, offsets):
            return fn(x, offsets, dummy, 2, None, None, total).values()

        def oracle(x, offsets):
            return torch.cat([x[i, :, :n] for i, n in enumerate(vals)], dim=1)

        return autograd_case(
            {"x": rand(b, 3, l, d), "offsets": idx}, ("x",), forward, oracle
        )
    x = rand(b, l, d)
    if op == "nested_mask":
        mask = torch.arange(l)[None, :] < lengths[:, None]
        fn = import_module(
            "flag_gems.ops._nested_tensor_from_mask"
        )._nested_tensor_from_mask
        return autograd_case(
            {"x": x, "mask": mask},
            ("x",),
            lambda x, m: fn(x, m).values(),
            lambda x, m: x[m].reshape(-1),
        )
    if op in ("nested_contig", "nested_box"):
        width = d if op == "nested_contig" else d - 3
        sizes = torch.stack([lengths, torch.full_like(lengths, width)], dim=1)
        fn = import_module("flag_gems.ops._nested_from_padded")._nested_from_padded

        def oracle(x, sz):
            return torch.cat(
                [x[i, :n, :w].reshape(-1) for i, (n, w) in enumerate(sz.tolist())]
            )

        return autograd_case(
            {"x": x, "sizes": sizes},
            ("x",),
            lambda x, sz: fn(x, sz.cpu()).values(),
            oracle,
        )
    raise KeyError(op)
