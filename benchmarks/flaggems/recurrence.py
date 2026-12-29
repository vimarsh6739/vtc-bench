"""Joint sequence and final-state cotangents for single-layer recurrent calls."""

if __package__:
    from .contracts import Case, autograd_case
else:
    from contracts import Case, autograd_case

OPS = (
    "rnn_tanh_batch_first",
    "rnn_tanh_packed_vector",
    "rnn_tanh_packed_vector_ragged",
    "rnn_tanh_packed_dot",
    "rnn_tanh_packed_dot_ragged",
    "rnn_tanh_vector",
    "rnn_tanh_dot",
    "rnn_tanh_projection",
    "rnn_tanh_split",
)


def make(op, config, rand, generated):
    import importlib
    import torch
    import triton
    from types import SimpleNamespace

    r = importlib.import_module("flag_gems.ops.rnn_tanh")
    key = op.removeprefix("rnn_tanh_")
    t, b, i, h = (3, 5, 19, 17) if config == "tail" else (6, 16, 32, 32)
    if key == "batch_first":
        x = rand(t, b, i)

        def copy(x):
            y = x.new_empty((b, t, i))
            r.rnn_tanh_batch_first_copy_kernel[(triton.cdiv(x.numel(), 256),)](
                x, y, t, b, i, BLOCK=256
            )
            return y

        def backward(xs, ys, dy):
            if generated:
                return r._batch_first_vjp(xs[0], dy[0])
            dx = torch.empty_like(xs[0])
            g = dy[0]
            r.rnn_tanh_copy_3d_kernel[(triton.cdiv(dx.numel(), 256),)](
                g, dx, t, b, i, g.stride(1), g.stride(0), g.stride(2), BLOCK=256
            )
            return dx

        return Case(dict(x=x), ("x",), copy, lambda x: x.transpose(0, 1), backward)

    if key == "vector":
        i, h = (7, 9) if config == "tail" else (8, 8)

    def new(*shape):
        return rand(*shape) * 0.03

    if key.startswith("packed_"):
        sizes = [b, b // 2, 1] if key.endswith("_ragged") else [b]
        if "vector" in key:
            i, h = (7, 9) if config == "tail" else (8, 8)
        inputs = dict(
            x=new(sum(sizes), i),
            hx=new(1, b, h),
            u=new(h, i),
            w=new(h, h),
            p=new(h),
            q=new(h),
        )
        batch_sizes = torch.tensor(sizes, dtype=torch.long)

        def forward(x, z, *params):
            return r.rnn_tanh_data(
                x, batch_sizes, z, params, True, 1, 0.0, False, False
            )

        def reference(x, z, u, w, p, q):
            state = z[0]
            seq = []
            for chunk in x.split(sizes):
                m = chunk.shape[0]
                next_state = torch.tanh(chunk @ u.t() + p + state[:m] @ w.t() + q)
                seq.append(next_state)
                state = torch.cat([next_state, state[m:]])
            return torch.cat(seq), state.unsqueeze(0)

        return autograd_case(
            inputs,
            tuple(inputs),
            forward,
            reference,
            differentiable=(0, 1),
            handwritten_launches=len(sizes) + 4,
            generated_launches=len(sizes),
            reference_preprocess=("rnn_tanh_copy_3d_kernel",) * 2,
        )

    inputs = dict(
        x=new(t, b, i), hx=new(1, b, h), u=new(h, i), w=new(h, h), p=new(h), q=new(h)
    )
    if key == "projection":
        return _projection_case(
            r, {k: inputs[k] for k in ("x", "u", "p", "q")}, generated
        )

    def oracle(x, z, u, w, p, q):
        state = z[0]
        seq = []
        for row in x:
            state = torch.tanh(row @ u.t() + p + state @ w.t() + q)
            seq.append(state)
        return torch.stack(seq), state.unsqueeze(0)

    opts = dict(
        differentiable=(0, 1),
        handwritten_launches=5,
        reference_preprocess=("rnn_tanh_copy_3d_kernel",) * 2,
    )

    if key != "split":

        def forward(x, z, *params):
            return r._rnn_tanh_impl(
                x,
                z,
                params,
                True,
                1,
                0.0,
                False,
                False,
                False,
                prefer_persistent_dot=key == "vector",
            )

        return autograd_case(inputs, tuple(inputs), forward, oracle, **opts)

    def forward(x, z, u, w, p, q):
        linear = _linear(r, x, u, p, q)
        y = x.new_empty((t, b, h))
        state = torch.empty_like(z)
        r.rnn_tanh_recurrent_persistent_kernel[(triton.cdiv(b, 16),)](
            z,
            w,
            linear,
            y,
            state,
            t,
            b,
            h,
            *z.stride(),
            *w.stride(),
            h,
            0,
            0,
            BLOCK_B=16,
            BLOCK_H=triton.next_power_of_2(h),
            num_warps=4,
            num_stages=2,
        )
        return y, state

    def backward(xs, ys, dy):
        x, z, *params = xs
        if generated:
            ctx = SimpleNamespace(
                has_biases=True,
                train=False,
                dropout=0.0,
                dropout_seed=0,
                dropout_offset=0,
                num_layers=1,
                bidirectional=False,
                batch_first=False,
                schedules=["split"],
                needs_input_grad=(True, True) + (False,) * 7 + (True,) * 4,
            )
            dx, dz, dparams = r._dense_vjp(ctx, *dy, x, z, params, (ys[0],))
        else:
            dx, dz, dparams = r._launch_backward(
                *dy, x, z, params, (ys[0],), True, 1, 0.0, False, False, False, 0, 0
            )
        return dx, dz, *dparams

    return Case(
        inputs,
        tuple(inputs),
        forward,
        oracle,
        backward,
        generated_launches=2,
        replay_launches=1,
        **opts,
    )


def _linear(r, x, u, p, q):
    import triton

    t, b, i = x.shape
    h = u.shape[0]
    rows = t * b
    y = x.new_empty((t, b, h))
    block = triton.next_power_of_2(h)
    r.rnn_tanh_input_linear_kernel[(triton.cdiv(rows, 16), 1)](
        x,
        u,
        p,
        q,
        y,
        rows,
        b,
        i,
        h,
        *x.stride(),
        *u.stride(),
        1,
        1,
        0.0,
        0,
        0,
        HAS_BIAS=True,
        APPLY_DROPOUT=False,
        BLOCK_M=16,
        BLOCK_N=block,
        BLOCK_K=triton.next_power_of_2(i),
        num_warps=4,
        num_stages=2,
    )
    return y


def _projection_case(r, inputs, generated):
    import torch
    import triton

    def forward(x, u, p, q):
        return _linear(r, x, u, p, q)

    def oracle(x, u, p, q):
        return x @ u.t() + p + q

    def backward(xs, ys, dy):
        (g,) = dy
        x, u, p, q = xs
        t, b, i = x.shape
        h = u.shape[0]
        rows = t * b
        if generated:
            grads = tuple(torch.zeros_like(a) for a in xs)
            r._projection(*xs, (0.0, 0, 0), False, (g, *grads, ()))
            return grads
        dx, du, dp, dq = (torch.empty_like(a) for a in xs)
        r.rnn_tanh_dx_kernel[(triton.cdiv(rows, 16), triton.cdiv(i, 32))](
            g,
            u,
            dx,
            rows,
            b,
            i,
            h,
            *dx.stride(),
            *u.stride(),
            0.0,
            0,
            0,
            ADD=False,
            APPLY_DROPOUT=False,
            BLOCK_M=16,
            BLOCK_N=32,
            BLOCK_K=32,
        )
        r.rnn_tanh_dw_ih_kernel[(triton.cdiv(h, 32), triton.cdiv(i, 32))](
            g,
            x,
            du,
            rows,
            b,
            i,
            h,
            *x.stride(),
            0.0,
            0,
            0,
            APPLY_DROPOUT=False,
            BLOCK_M=32,
            BLOCK_N=32,
            BLOCK_K=32,
        )
        r.rnn_tanh_dbias_kernel[(triton.cdiv(h, 32),)](
            g, dp, dq, rows, h, BLOCK_H=32, BLOCK_R=32
        )
        return dx, du, dp, dq

    return Case(
        inputs, tuple(inputs), forward, oracle, backward, handwritten_launches=3
    )
