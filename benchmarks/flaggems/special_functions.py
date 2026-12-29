"""Differentiation on the supported real domains of special functions."""

if __package__:
    from .contracts import Case, autograd_case
else:
    from contracts import Case, autograd_case

OPS = (
    "igamma_inplace",
    "igammac_inplace",
    "zeta",
    "zeta_double",
    "zeta_strided",
    "zeta_strided_double",
    "special_log1p",
    "special_i0",
    "special_logit",
    "special_sinc",
    "special_log_softmax_small",
    "special_log_softmax_large",
    "special_log_softmax_chunked",
    "special_log_softmax_interior",
    "igamma",
    "igammac",
)


def scipy_gammaincc(a, x):
    # The CPU PyTorch primal loses precision around a == x for large
    # shape parameters. The ordinary PyTorch VJP is accurate there.
    import torch
    from scipy.special import gammaincc

    return torch.from_numpy(gammaincc(a.detach().numpy(), x.detach().numpy()))


def make(op, config, rand, generated):
    from importlib import import_module
    import torch

    if op.startswith("zeta"):
        mod = import_module("flag_gems.ops.special_zeta")
        strided = "strided" in op
        shape = (
            (4, 512 if config == "tail" else 4096)
            if strided
            else (2063 if config == "tail" else 16384,)
        )
        x = rand(*shape).abs() + 1.25
        q = rand(*shape).abs() + 0.5
        if strided:
            x, q = x.t(), q.t()
        args = dict(x=x, q=q)
        options = dict(
            registered_ops=("mul", "mul_scalar", "neg", "add"),
            handwritten_launches=5,
            capture_graph=not strided,
        )
        if generated:
            return Case(
                args,
                ("q",),
                mod.special_zeta,
                torch.special.zeta,
                lambda xs, ys, dy: mod.positive_zeta_vjp(dy[0], *xs),
                **options,
            )
        return autograd_case(
            args, ("q",), mod.special_zeta, torch.special.zeta, **options
        )

    if op.startswith("special_"):
        return _aliased(op, config, rand, generated)

    if op in ("igamma_inplace", "igammac_inplace"):
        name = op.removesuffix("_inplace")
        m = import_module("flag_gems.ops." + name + "_")
        count = 1391 if config == "tail" else 4096
        a = 0.25 + 3 * rand(count).tanh().abs()
        x = 0.2 + 3 * rand(count).tanh().abs()
        a[:6] = a.new_tensor([2.0, 3.0, 1.0, 2.5, 0.5, 1.5])
        x[:6] = x.new_tensor([1.0, 2.0, 2.0, 3.5, 0.8, 2.5])

        def forward(a, x):
            return getattr(m, name + "_")(a.clone(), x)

        if generated:
            fn = m.inplace_vjp
        else:
            fn = getattr(import_module("flag_gems.ops." + name), name + "_backward")
        return Case(
            dict(a=a, x=x),
            ("x",),
            forward,
            getattr(torch, name),
            lambda xs, ys, dy: fn(dy[0], *xs),
        )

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


def _aliased(op, config, rand, generated):
    """Separate definitions under special_* sharing a mathematical backward."""
    from importlib import import_module
    import torch

    tail = config == "tail"
    if op.startswith("special_log_softmax_"):
        alias = "special_log_softmax"
        variant = op.removeprefix(alias + "_")
        shape = {
            "small": (67, 73) if tail else (512, 1024),
            "large": (9, 1057) if tail else (32, 2048),
            "chunked": (5, 4201) if tail else (16, 8192),
            "interior": (3, 1031, 5) if tail else (8, 2048, 8),
        }[variant]
        x = rand(*shape)
        x[0] = 0.0
        args = (1,)
        kwargs = {}
    else:
        alias = op
        x = rand(2137 if tail else 16384)
        args = ()
        kwargs = {}
        if alias == "special_i0":
            x *= 2
            x[:7] = x.new_tensor([0.0, -0.0, -2.0, 2.0, -3.75, 3.75, 5.0])
        elif alias == "special_log1p":
            x = x.abs() - 0.875
        elif alias == "special_logit":
            x = x.sigmoid()
            x[:6] = x.new_tensor([0.0, 0.125, 0.875, 1.0, -1.0, 1.5])
            kwargs = {"eps": 0.125}
        elif alias == "special_sinc":
            x = (x * 64).round() / 64
            x[0] = 0.0
    name = alias.removeprefix("special_")
    fn = getattr(import_module("flag_gems.ops." + alias), alias)
    oracle = getattr(torch.special, name)

    def forward(x):
        return fn(x, *args, **kwargs)

    def reference(x):
        return oracle(x, *args, **kwargs)

    if generated:
        return autograd_case(dict(x=x), ("x",), forward, reference)
    reverse = (
        getattr(import_module("flag_gems.ops." + name), name + "_backward")
        if name != "logit"
        else import_module("flag_gems.ops.logit_backward").logit_backward
    )

    def backward(xs, ys, dy):
        if name == "log_softmax":
            return reverse(dy[0], ys[0], 1, x.dtype)
        return reverse(dy[0], xs[0], **kwargs)

    return Case(dict(x=x), ("x",), forward, reference, backward)
