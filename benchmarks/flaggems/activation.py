"""Activation primals, including operators with auxiliary outputs."""

if __package__:
    from .contracts import Case, autograd_case
else:
    from contracts import Case, autograd_case

OPS = (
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


def make(op, config, rand, generated):
    import flag_gems as fg
    import torch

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
