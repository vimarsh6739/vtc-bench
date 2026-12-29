"""Differentiation on the supported real domains of special functions."""

if __package__:
    from .contracts import autograd_case
else:
    from contracts import autograd_case

OPS = ("igamma", "igammac")


def scipy_gammaincc(a, x):
    # The CPU PyTorch primal loses precision around a == x for large
    # shape parameters. The ordinary PyTorch VJP is accurate there.
    import torch
    from scipy.special import gammaincc

    return torch.from_numpy(gammaincc(a.detach().numpy(), x.detach().numpy()))


def make(op, config, rand, generated):
    from importlib import import_module
    import torch

    if op.startswith("igamma"):
        name = op
        m = import_module("flag_gems.ops." + name)
        fn = getattr(m, name + "_vtc" if generated else name)
        n = 613 if config == "tail" else 4096
        a = 0.125 + 3.25 * rand(n).tanh().abs()
        x = 0.125 + 5.75 * rand(n).tanh().abs()
        # Include inactive zero divisors and both sides of x == a+1.
        a[:8] = torch.tensor([2, 3, 4, 2.5, 1.5, 0.125, 1.5, 3.5], dtype=a.dtype)
        x[:8] = torch.tensor([1, 2, 3, 3.5, 2.49, 0.875, 2.51, 30], dtype=x.dtype)
        if name == "igammac":
            # Exercise the large-a expansion and its removable singularity.
            a[8:14] = torch.tensor([32, 48, 128, 256, 256, 400], dtype=a.dtype)
            x[8:14] = torch.tensor([32, 48.125, 127, 255.75, 256, 401], dtype=x.dtype)
        return autograd_case(
            dict(a=a, x=x),
            ("x",),
            fn,
            getattr(torch, name),
            primal_reference=scipy_gammaincc if name == "igammac" else None,
        )
    raise ValueError(op)
