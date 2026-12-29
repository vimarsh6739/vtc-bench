"""Activation primals, including operators with auxiliary outputs."""

if __package__:
    from .contracts import Case, autograd_case
else:
    from contracts import Case, autograd_case

OPS = (
    "safe_softmax",
    "turing_safe_softmax",
    "hopper_sqrt",
    "hopper_softmax",
    "nvidia_gelu",
    "nvidia_gelu_tanh",
    "rrelu_plain",
    "rrelu_draws",
    "ndtri",
    "ndtri_strided",
    "special_erfinv",
    "digamma",
    "psi",
    "psi_double",
    "psi_strided",
    "psi_strided_double",
    "poly_digamma_small",
    "poly_digamma",
    "poly_digamma_strided",
    "poly_trigamma_small",
    "poly_trigamma",
    "poly_trigamma_strided",
    "poly_zeta",
    "i0",
    "special_i1",
    "special_i0e",
    "special_log_ndtr",
    "rrelu_eval",
    "rrelu_sampled",
    "rrelu_fused",
    "gru_cell",
    "gru_cell_bias",
    "gru_cell_large",
    "lstm_cell",
    "lstm_cell_bias",
    "acosh",
    "asinh",
    "sinc",
    "silu",
    "special_entr",
    "expm1",
    "sin",
    "cos",
    "cosh",
    "celu",
    "elu",
    "relu",
    "logit",
    "softplus",
    "softshrink",
    "hardshrink",
    "log_sigmoid",
    "log_sigmoid_forward",
)


def _nvidia_gelu(op, config, rand):
    from flag_gems.runtime.backend._nvidia.ops.gelu import Gelu
    import torch

    form = "tanh" if op.endswith("_tanh") else "none"
    m, n = (67, 73) if config == "tail" else (512, 1024)
    return autograd_case(
        dict(x=rand(m, n)),
        ("x",),
        lambda x: Gelu.apply(x, form),
        lambda x: torch.nn.functional.gelu(x, approximate=form),
    )


def _hopper_softmax(op, config, rand, generated):
    import torch
    from importlib import import_module

    mod = import_module("flag_gems.runtime.backend._nvidia.hopper.ops.softmax")
    m, n = (19, 2049) if config == "tail" else (128, 4097)
    x = rand(m, n)
    x[0, -1] = 7
    x[1, -1] = -torch.inf
    x[2, 0] = x[2, -1] = 9
    x[3, ::4] = -torch.inf
    ref = lambda a: torch.softmax(a, -1)
    if generated:
        return Case(
            {"x": x},
            ("x",),
            mod._TailSoftmax.apply,
            ref,
            lambda xs, ys, dy: mod.single_tail_vjp(dy[0], xs[0], ys[0]),
        )
    return autograd_case({"x": x}, ("x",), mod._TailSoftmax.apply, ref)


def _hopper_sqrt(op, config, rand, generated):
    import torch
    from importlib import import_module

    mod = import_module("flag_gems.runtime.backend._nvidia.hopper.ops.sqrt")
    x = rand(4391 if config == "tail" else 65536).abs() + 0.25
    if generated:
        return Case(
            {"x": x},
            ("x",),
            mod.sqrt,
            torch.sqrt,
            lambda xs, ys, dy: mod.sqrt_primal_vjp(dy[0], xs[0], ys[0]),
        )
    return autograd_case({"x": x}, ("x",), mod.sqrt, torch.sqrt)


def make(op, config, rand, generated):
    if op == "hopper_sqrt":
        return _hopper_sqrt(op, config, rand, generated)
    if op == "hopper_softmax":
        return _hopper_softmax(op, config, rand, generated)
    if op in ("safe_softmax", "turing_safe_softmax"):
        from importlib import import_module
        import torch

        turing = op.startswith("turing")
        mod = import_module(
            "flag_gems.runtime.backend._nvidia.turing.ops._safe_softmax"
            if turing
            else "flag_gems.ops._safe_softmax"
        )
        if turing:
            shape = (19, 4149) if config == "tail" else (128, 8192)
        else:
            shape = (35, 193) if config == "tail" else (512, 1024)
        x = rand(*shape)
        x[0].fill_(-torch.inf)
        x[1, ::3] = -torch.inf
        x[2, 0] = x[2, -1] = 8.0
        x[3, -1] = 1000.0

        def vjp(xs, ys, dy):
            if generated:
                return mod.safe_softmax_vjp(dy[0], xs[0], ys[0])
            from flag_gems.ops.softmax import softmax_backward

            return softmax_backward(dy[0], ys[0], -1, xs[0].dtype)

        cast = ("_copy_value_kernel_rank_1",) if x.dtype != torch.float32 else ()
        return Case(
            dict(x=x),
            ("x",),
            mod._safe_softmax,
            lambda a: torch.ops.aten._safe_softmax(a, -1),
            vjp,
            preprocess=cast * 2,
            postprocess=cast,
        )
    if op.startswith("nvidia_gelu"):
        return _nvidia_gelu(op, config, rand)
    import flag_gems as fg
    import torch

    if op in ("ndtri", "ndtri_strided"):
        forward = fg.special_ndtri
        if generated:
            from flag_gems.ops.special_ndtri import special_ndtri_vtc

            forward = special_ndtri_vtc
        x = rand(3, 683 if config == "tail" else 4096).sigmoid()
        x[0, :6] = x.new_tensor([0.005, 0.02, 0.03125, 0.5, 0.96875, 0.995])
        if op == "ndtri_strided":
            x = x.t()
        return autograd_case(dict(x=x), ("x",), forward, torch.special.ndtri)
    if op == "special_erfinv":
        x = rand(2071 if config == "tail" else 16384).tanh() * 0.93
        x[:3] = x.new_tensor([0.0, -0.92, 0.92])
        if generated:
            return autograd_case(dict(x=x), ("x",), fg.special_erfinv, torch.erfinv)

        def hand(xs, ys, dy):
            return (fg.erfinv_backward(dy[0], xs[0]),)

        return Case(dict(x=x), ("x",), fg.special_erfinv, torch.erfinv, hand)
    if op == "digamma":
        x = rand(2063 if config == "tail" else 8192).abs() + 0.25
        x[:4] = x.new_tensor([-0.25, -0.5, -1.5, -1.875])
        return autograd_case(dict(x=x), ("x",), fg.digamma, torch.digamma)
    if op.startswith("psi"):
        strided = "strided" in op
        x = rand(3, 683 if config == "tail" else 4096).abs().remainder(0.75) + 0.125
        x[0, :7] = x.new_tensor([-0.5, -0.125, -1.5, -3.625, 1.0, 6.0, 10.0])
        if strided:
            x = x.t()

        def oracle(x):
            # Evaluate psi by recurrence to avoid ATen's truncated
            # trigamma approximation at small arguments.
            result = torch.digamma(x + 20.0)
            for i in range(20):
                result = result - 1.0 / (x + i)
            return result

        return autograd_case(
            dict(x=x), ("x",), fg.special_psi, oracle, capture_graph=not strided
        )
    if op.startswith("poly_"):
        order = 2 if op == "poly_zeta" else int("trigamma" in op)
        strided = op.endswith("_strided")
        small = op.endswith("_small") or order == 2 or strided
        size = (
            (2053 if config == "tail" else 8192)
            if small
            else (65717 if config == "tail" else 131072)
        )
        x = (rand(3, size) if strided else rand(size)).abs() + 0.5
        if strided:
            x = x.t()
        return autograd_case(
            dict(x=x),
            ("x",),
            lambda x: fg.polygamma(order, x),
            lambda x: torch.polygamma(order, x),
            preprocess=("_copy_kernel_kernel_rank_2",) if strided else (),
            kernel_scope=not strided and x.dtype == torch.float32,
            postprocess=("mul_kernel",) if x.dtype != torch.float32 else (),
        )
    if op in ("i0", "special_i1", "special_i0e", "special_log_ndtr"):
        x = rand(2137 if config == "tail" else 16384) * 2
        x[:7] = x.new_tensor([0.0, -0.0, -2.0, 2.0, -3.75, 3.75, 5.0])
        return autograd_case(
            dict(x=x),
            ("x",),
            getattr(fg, op),
            getattr(torch.special, op.removeprefix("special_")),
        )
    if op.startswith("rrelu_"):
        return _rrelu(op, config, rand, generated)
    if op.startswith(("gru_cell", "lstm_cell")):
        gru = op.startswith("gru")
        bias = op.endswith(("bias", "large"))
        batch = (
            (513 if config == "tail" else 1024)
            if op.endswith("large")
            else (17 if config == "tail" else 128)
        )
        hidden = 73 if config == "tail" else 128
        width = (3 if gru else 4) * hidden
        inputs = {
            "input": rand(batch, width),
            "hidden": rand(batch, width),
            "state": rand(batch, hidden),
        }
        if bias:
            inputs.update(input_bias=rand(width), hidden_bias=rand(width))
        primal = fg._thnn_fused_gru_cell if gru else fg._thnn_fused_lstm_cell

        def oracle(x, h, state, *biases):
            if biases:
                x = x + biases[0]
                h = h + biases[1]
            if gru:
                ir, iz, inn = x.chunk(3, 1)
                hr, hz, hn = h.chunk(3, 1)
                reset = (ir + hr).sigmoid()
                update = (iz + hz).sigmoid()
                new = (inn + reset * hn).tanh()
                return (
                    (1 - update) * new + update * state,
                    torch.cat((reset, update, new, state, hn), 1),
                )
            a, b, c, d = (x + h).chunk(4, 1)
            gates = (a.sigmoid(), b.sigmoid(), c.tanh(), d.sigmoid())
            cell = gates[1] * state + gates[0] * gates[2]
            return gates[3] * cell.tanh(), cell, torch.cat(gates, 1)

        meta = dict(
            differentiable=(0,) if gru else (0, 1),
            handwritten_launches=3 if op.endswith("large") else 2 if bias else 1,
        )
        if generated:
            return autograd_case(inputs, tuple(inputs), primal, oracle, **meta)

        def backward(xs, ys, dy):
            with torch.no_grad():
                if gru:
                    grads = fg._thnn_fused_gru_cell_backward(dy[0], ys[-1], bias)
                else:
                    grads = fg._thnn_fused_lstm_cell_backward(
                        *dy, xs[2], ys[1], ys[2], bias
                    )
            return grads[: len(xs)]

        return Case(inputs, tuple(inputs), primal, oracle, backward, **meta)
    rows, cols = (67, 73) if config == "tail" else (512, 1024)

    import torch.nn.functional as F

    x = rand(rows, cols)
    x[0, :3] = torch.tensor([0.0, 0.5, -0.5])
    if op in ("asinh", "sinc", "silu", "special_entr"):
        from importlib import import_module

        mod = import_module(f"flag_gems.ops.{op}")
        if op == "special_entr":
            x = x.abs() + 0.125
            reference = torch.special.entr
        else:
            reference = F.silu if op == "silu" else getattr(torch, op)
        if op == "sinc":
            # Samples at integer multiples of 1/64, including the origin.
            # reference_issues.py also checks the unrounded near-zero input.
            x = (x * 64).round() / 64
        fn = getattr(mod, op)
        if generated and op == "special_entr":
            return Case(
                {"x": x},
                ("x",),
                fn,
                reference,
                lambda xs, ys, dy: mod.special_entr_primal_vjp(dy[0], xs[0]),
            )
        if op == "asinh" and x.dtype in (torch.float16, torch.bfloat16):
            cast = "_copy_kernel_kernel_rank_2"
            return autograd_case(
                {"x": x},
                ("x",),
                fn,
                reference,
                preprocess=(cast, cast),
                postprocess=(cast,),
                kernel_scope=False,
            )
        return autograd_case({"x": x}, ("x",), fn, reference)
    if op in ("acosh", "expm1", "sin", "cos", "cosh"):
        from importlib import import_module

        mod = import_module(f"flag_gems.ops.{op}")
        if op == "acosh":
            x = x.abs() + 1.125
        if op in ("acosh", "expm1") and generated:
            fn = getattr(mod, op + "_primal_vjp")

            def backward(xs, ys, dy):
                return fn(dy[0], xs[0], *ys) if op == "expm1" else fn(dy[0], xs[0])

            return Case(
                {"x": x}, ("x",), getattr(mod, op), getattr(torch, op), backward
            )
        return autograd_case({"x": x}, ("x",), getattr(mod, op), getattr(torch, op))
    if op == "celu":
        return autograd_case(
            {"x": x},
            ("x",),
            lambda x: fg.celu(x, alpha=0.75),
            lambda x: F.celu(x, alpha=0.75),
        )
    if op == "elu":
        return Case(
            {"x": x},
            ("x",),
            lambda x: fg.elu(x, 1.25, 0.75, 1.0),
            lambda x: F.elu(x, 1.25) * 0.75,
            lambda xs, ys, dy: fg.elu_backward(dy[0], 1.25, 0.75, 1.0, False, xs[0]),
        )
    if op == "relu":
        return Case(
            {"x": x},
            ("x",),
            fg.relu,
            torch.relu,
            lambda xs, ys, dy: fg.relu_backward(dy[0], ys[0]),
        )
    if op == "logit":
        x = x.sigmoid()
        x[0, :4] = torch.tensor([0.0, 0.125, 0.875, 1.0])
        return Case(
            {"x": x},
            ("x",),
            lambda x: fg.logit(x, eps=0.125),
            lambda x: torch.logit(x, eps=0.125),
            lambda xs, ys, dy: fg.logit_backward(dy[0], xs[0], eps=0.125),
        )
    if op == "softplus":
        from importlib import import_module

        mod = import_module("flag_gems.ops.softplus")
        fn = mod.softplus_primal_vjp if generated else mod.softplus_backward
        return Case(
            {"x": x},
            ("x",),
            lambda x: fg.softplus(x, 1.5, 5.0),
            lambda x: F.softplus(x, 1.5, 5.0),
            lambda xs, ys, dy: fn(dy[0], xs[0], 1.5, 5.0),
        )
    if op == "softshrink":
        return Case(
            {"x": x},
            ("x",),
            fg.softshrink,
            F.softshrink,
            lambda xs, ys, dy: fg.softshrink_backward(dy[0], xs[0]),
        )
    if op == "hardshrink":
        return Case(
            {"x": x},
            ("x",),
            fg.hardshrink,
            F.hardshrink,
            lambda xs, ys, dy: fg.hardshrink_backward(dy[0], xs[0]),
        )
    if op == "log_sigmoid":
        return Case(
            {"x": x},
            ("x",),
            fg.log_sigmoid,
            F.logsigmoid,
            lambda xs, ys, dy: fg.log_sigmoid_backward(
                dy[0], xs[0], xs[0].new_empty(0)
            ),
        )
    if op == "log_sigmoid_forward":
        from flag_gems.ops.log_sigmoid_forward import log_sigmoid_forward_backward

        return Case(
            {"x": x},
            ("x",),
            fg.log_sigmoid_forward,
            lambda x: (F.logsigmoid(x), torch.exp(-x.abs())),
            lambda xs, ys, dy: log_sigmoid_forward_backward(dy[0], xs[0], ys[1]),
        )
    raise KeyError(op)


def _philox(n, block, seed, offset):
    """Replay the four-word training sampler on CPU with integer arithmetic."""
    import torch

    programs = (n + block * 4 - 1) // (block * 4)
    mask = (1 << 32) - 1
    a = (torch.arange(programs * block, dtype=torch.long) + (offset & mask)) & mask
    b, c, d = offset >> 32, 0, 0
    k, l = seed & mask, (seed >> 32) & mask
    for _ in range(10):
        ac = a * 0xD2511F53
        bd = c * 0xCD9E8D57
        a, b, c, d = (
            ((bd >> 32) ^ b ^ k) & mask,
            bd & mask,
            ((ac >> 32) ^ d ^ l) & mask,
            ac & mask,
        )
        k, l = (k + 0x9E3779B9) & mask, (l + 0xBB67AE85) & mask
    words = torch.stack(
        [t.reshape(programs, block) for t in (a, b, c, d)], 1
    ).flatten()[:n]
    magnitude = torch.minimum(words, mask - words)
    return magnitude.float() * 4.6566127342e-10


def _rrelu(op, config, rand, generated):
    from importlib import import_module
    import torch

    m = import_module("flag_gems.ops.rrelu_with_noise")
    bwd = import_module("flag_gems.ops.rrelu_with_noise_backward")
    n = 4113 if config == "tail" else 16384
    x = rand(n)
    x[::79] = 0
    low, high = 0.125, 0.375
    if op in ("rrelu_plain", "rrelu_draws"):
        mod = import_module("flag_gems.ops.rrelu")
        training = op == "rrelu_draws"
        inputs = dict(x=x)
        if training:
            inputs["noise"] = rand(n).sigmoid() * (high - low) + low
            inputs["effective"] = torch.where(x > 0, 1.0, inputs["noise"])

        def reference(x, noise=0.25, effective=None):
            return torch.where(x > 0, x, x * noise)

        if generated:
            return autograd_case(
                inputs,
                ("x",),
                (
                    (lambda x, noise, effective: mod._SampledRrelu.apply(x, noise))
                    if training
                    else lambda x: mod.rrelu(x, low, high)
                ),
                reference,
            )

        def primal(x, noise=None, effective=None):
            return (
                mod.rrelu_with_noise_forward(x, noise)
                if training
                else mod.rrelu(x, low, high)
            )

        # The standalone handwritten training backward consumes the
        # effective slope on both branches. Prepare this API argument
        # outside the timed region from the same supplied random draws.
        def hand(xs, ys, dy):
            return (
                bwd.rrelu_with_noise_backward(
                    dy[0], xs[0], xs[2] if training else xs[0], low, high, training
                ),
            )

        return Case(inputs, ("x",), primal, reference, hand)
    if op == "rrelu_eval":
        return Case(
            dict(x=x),
            ("x",),
            lambda a: m._rrelu_with_noise_eval(a, 0.25),
            lambda a: torch.where(a > 0, a, a * 0.25),
            lambda xs, ys, dy: (
                bwd.rrelu_with_noise_backward(
                    dy[0], xs[0], torch.empty_like(xs[0]), low, high, False
                ),
            ),
        )
    if op == "rrelu_fused":
        seed = torch.initial_seed()
        offset = 1236
        kernel = m._rrelu_with_noise_train_kernel
        block = kernel.values["BLOCK"]({"N": n})
        draws = _philox(n, block, seed, offset).double() * (high - low) + low

        def forward(t):
            noise = torch.empty_like(t)
            out = torch.empty_like(t)
            kernel[((n + block * 4 - 1) // (block * 4),)](
                t, noise, out, n, low, high, seed, offset
            )
            return out, noise

        inputs = dict(x=x)
    else:
        draws = rand(n).sigmoid() * (high - low) + low
        inputs = dict(x=x, draws=draws)
        forward = m._rrelu_with_noise_train

    def oracle(t, supplied=None):
        slopes = draws if supplied is None else supplied
        effective = torch.where(t <= 0, slopes.double(), 1.0)
        return t * effective, effective

    def backward(xs, ys, dy):
        if op == "rrelu_sampled" and generated:
            return (bwd._sampled(dy[0], ys[1]),)
        return (bwd.rrelu_with_noise_backward(dy[0], xs[0], ys[1], low, high, True),)

    return Case(inputs, ("x",), forward, oracle, backward)
