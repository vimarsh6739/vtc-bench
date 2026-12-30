"""Alternative entry points with existing, equivalent derivative callbacks."""

if __package__:
    from .contracts import Case
else:
    from contracts import Case

OPS = (
    "special_gammainc",
    "special_gammaln",
    "negative",
    "absolute",
    "absolute_complex",
    "relu6",
    "relu6_inplace",
    "selu",
    "selu_inplace",
    "special_expit",
    "native_channel_shuffle",
    "masked_scale",
    "exp2",
    "square",
    "square_half",
    "clip",
    "clip_min",
    "clip_max",
    "prelu_channels",
    "prelu_shared",
)


def make(op, config, rand, generated):
    from importlib import import_module
    from types import SimpleNamespace
    import torch
    import torch.nn.functional as F

    def module(name):
        return import_module("flag_gems.ops." + name)

    name = {
        "absolute_complex": "absolute",
        "relu6_inplace": "relu6_",
        "selu_inplace": "selu_",
        "clip_min": "clip",
        "clip_max": "clip",
        "square_half": "square",
        "masked_scale": "_masked_scale",
        "prelu_shared": "prelu",
        "prelu_channels": "prelu",
    }.get(op, op)
    mod = module(name)
    f = getattr(mod, name)
    tail = config == "tail"
    x = rand(67, 73) if tail else rand(512, 1024)
    key = ("x",)
    if name == "special_gammainc":
        n = 613 if tail else 4096
        a = 0.5 + 3 * rand(n).abs().tanh()
        x = 0.375 + 5 * rand(n).abs().tanh()
        a[:5] = torch.tensor([2.0, 3.0, 4.0, 2.5, 3.5])
        x[:5] = torch.tensor([1.0, 2.0, 3.0, 3.5, 7.0])

        def backward(xs, ys, dy):
            if generated:
                return mod.primal_vjp(dy[0], *xs)
            return module("igamma").igamma_backward(dy[0], *xs)

        return Case(
            {"a": a, "x": x}, key, f, torch.special.gammainc, backward, diagonal_jvp=True
        )
    if name == "special_gammaln":
        # Include positive integer points and reflections away from poles.
        x = x.abs().tanh() * 6 + 0.375
        x[::4] = -x[::4].floor() - 0.375
        x[1, :3] = torch.tensor([1.0, 2.0, 3.0])

        def backward(xs, ys, dy):
            if generated:
                return mod.primal_vjp(dy[0], xs[0])
            return module("lgamma_").lgamma_backward(dy[0], xs[0])

        return Case(
            {"x": x},
            key,
            f,
            torch.special.gammaln,
            backward,
            handwritten_launches=2,
            registered_ops=("mul",),
        )
    if name == "native_channel_shuffle":
        groups = 3 if tail else 8
        x = rand(7, 15, 5, 11) if tail else rand(32, 64, 16, 16)

        def backward(xs, ys, dy):
            a = xs[0]
            if generated:
                return mod.primal_vjp(dy[0], a, groups)
            return module("channel_shuffle")._make_channel_gradient(
                a.shape, a.dtype, a.device, a.numel(), a.size(1) // groups
            )(dy[0])

        return Case(
            {"x": x},
            key,
            lambda a: f(a, groups),
            lambda a: torch.channel_shuffle(a, groups),
            backward,
        )
    if name == "prelu":
        scalar = op == "prelu_shared"
        x = rand(17, 23) if tail else rand(32, 64)
        x[1, 1:4] = 0
        w = rand(1 if scalar else x.size(1))

        def backward(xs, ys, dy):
            a, b = xs
            if generated:
                return mod.primal_vjp(dy[0], a, b)
            dx, dw = module("_prelu_kernel_backward")._prelu_kernel_backward(
                dy[0], a, b
            )
            contributions = dw.reshape(1, -1) if scalar else dw
            return dx, module("sum").sum_dim(contributions, [1 if scalar else 0])

        return Case(
            {"x": x, "weight": w},
            ("x", "weight"),
            f,
            F.prelu,
            backward,
            handwritten_launches=2,
        )
    if op == "absolute_complex":
        x = rand(*x.shape, 2)
        x[0, :4] = 0
        x[1, 0, 1] = 0

        def backward(xs, ys, dy):
            a = xs[0]
            if generated:
                return torch.view_as_real(
                    mod.complex_vjp(dy[0], torch.view_as_complex(a), ys[0])
                )
            return module("vector_norm").linalg_vector_norm_backward(
                dy[0], a, ys[0], 2, -1, False
            )

        return Case(
            {"x": x},
            key,
            lambda a: f(torch.view_as_complex(a)),
            lambda a: torch.view_as_complex(a).abs(),
            backward,
        )
    if name == "_masked_scale":
        mask = rand(*x.shape) > 0

        def backward(xs, ys, dy):
            if generated:
                return mod.primal_vjp(dy[0], *xs, 1.25)
            return module("native_dropout_backward").native_dropout_backward(
                dy[0], xs[1], 1.25
            )

        return Case(
            {"x": x, "mask": mask},
            key,
            lambda a, m: f(a, m, 1.25),
            lambda a, m: torch.where(m, a * 1.25, 0.0),
            backward,
        )
    x[0, :6] = torch.tensor([-1.0, -0.5, -0.0, 0.0, 0.5, 1.0], dtype=x.dtype)
    if name == "clip":
        suffix = op[4:]
        bounds = {"": (-0.5, 0.5), "_min": (-0.5,), "_max": (0.5,)}[suffix]

        def backward(xs, ys, dy):
            fn = (
                getattr(mod, op + "_vjp")
                if generated
                else getattr(
                    module("clamp" + suffix + "_backward"),
                    "clamp" + suffix + "_backward",
                )
            )
            return fn(dy[0], xs[0], *bounds)

        def forward(a):
            return f(a, None, *bounds) if suffix == "_max" else f(a, *bounds)

        return Case(
            {"x": x},
            key,
            forward,
            lambda a: getattr(torch, "clamp" + suffix)(a, *bounds),
            backward,
        )
    if name.startswith("relu6"):
        x[0, 6:9] = torch.tensor([5.0, 6.0, 7.0], dtype=x.dtype)
    if name.startswith("selu"):
        x[0, 6:8] = torch.tensor([-120.0, 100.0], dtype=x.dtype)

    def backward(xs, ys, dy):
        a, g = xs[0], dy[0]
        if generated:
            if name == "square":
                return getattr(mod, op + "_vjp")(g, a)
            if name in ("special_expit", "exp2"):
                return mod.primal_vjp(g, a, ys[0])
            return mod.primal_vjp(g, a)
        if name == "negative":
            return module("neg")._make_negative_backward(a)(g)
        if name == "absolute":
            return module("abs").abs_backward(g, a)
        if name == "square":
            ctx = SimpleNamespace(saved_tensors=(a,), exponent=2.0)
            return module("pow")._PowTensorScalar.backward(ctx, g)[0]
        if name == "exp2":
            ctx = SimpleNamespace(saved_tensors=(a, ys[0]), base=2.0)
            return module("pow")._PowScalarTensor.backward(ctx, g)[1]
        if name == "special_expit":
            return module("sigmoid").sigmoid_backward(g, ys[0])
        if name.startswith("relu6"):
            return module("hardtanh_backward").hardtanh_backward(g, a, 0.0, 6.0)
        if name.startswith("selu"):
            return module("elu").elu_backward(
                g, 1.6732632423543772, 1.0507009873554805, 1.0, False, a
            )
        raise AssertionError(name)

    oracle = {
        "negative": torch.neg,
        "absolute": torch.abs,
        "special_expit": torch.special.expit,
        "relu6": F.relu6,
        "selu": F.selu,
        "exp2": torch.exp2,
        "square": torch.square,
    }[name.rstrip("_")]
    return Case(
        {"x": x},
        key,
        lambda a: f(a.clone()) if name.endswith("_") else f(a),
        oracle,
        backward,
    )
