"""Fixed estimates, training statistics and state updates in batch norm."""

if __package__:
    from .contracts import Case, autograd_case
else:
    from contracts import Case, autograd_case

ENTRIES = {
    "batch_no_update": ("_batch_norm_no_update", "_batch_norm_no_update"),
    "batch_no_update_split": ("_batch_norm_no_update", "_batch_norm_no_update"),
    "batch_legit_eval": (
        "_native_batch_norm_legit_no_training",
        "_native_batch_norm_legit_no_training",
    ),
    "batch_norm": ("batch_norm", "batch_norm"),
    "batch_eval": ("batch_norm", "batch_norm"),
    "batch_index": ("_batch_norm_impl_index", "batch_norm_impl_index"),
    "batch_functional": (
        "_native_batch_norm_legit_functional",
        "_native_batch_norm_legit_functional",
    ),
    "batch_update": ("_batch_norm_with_update", "_batch_norm_with_update"),
}
FUNCTIONAL = ("batch_update_fused", "batch_update_split")
ENTRIES.update(dict.fromkeys(FUNCTIONAL, ("_batch_norm_with_update_functional",) * 2))
NVIDIA = ("cudnn_bn_nvidia", "cudnn_bn_nvidia_loop", "cudnn_bn_nvidia_split")
CUDNN = (
    *NVIDIA,
    "cudnn_bn_eval",
    "cudnn_bn_eval_double",
    "cudnn_bn_train",
    "cudnn_bn_train_double",
    "cudnn_bn_large",
    "cudnn_bn_large_double",
)
CHANNEL = ("batch_elemt", "batch_stats", "batch_stats_multi")
OPS = (*CHANNEL, *ENTRIES, *CUDNN)


def make(op, config, rand, generated):
    import torch
    from importlib import import_module

    eps = 1e-4
    momentum = 0.13
    tail = config == "tail"
    if op in CHANNEL:
        stats = import_module("flag_gems.ops.batch_norm_stats")
        elems = import_module("flag_gems.ops.batch_norm_elemt")
        if op == "batch_stats_multi":
            shape = (3, 257, 31) if tail else (4, 1024, 64)
        else:
            shape = (3, 7, 73) if tail else (8, 16, 1024)
        n, c, spatial = shape
        inputs = {"x": rand(*shape), "w": rand(c), "b": rand(c)}
        train = op != "batch_elemt"
        active = tuple(inputs)
        if not train:
            inputs.update(mu=rand(c), r=rand(c).abs() + 0.5)

        def forward(x, w, b, mu=None, r=None):
            if train:
                stat = (
                    stats.batch_norm_stats_vtc if generated else stats.batch_norm_stats
                )
                mu, r = stat(x, eps)
            element = (
                elems.batch_norm_elemt_vtc if generated else elems.batch_norm_elemt
            )
            y = element(x, w, b, mu, r)
            return (y, mu, r) if train else y

        def gold(x, w, b, mu=None, r=None):
            if train:
                return torch.native_batch_norm(x, w, b, None, None, True, 0.1, eps)
            return (x - mu[None, :, None]) * r[None, :, None] * w[None, :, None] + b[
                None, :, None
            ]

        kwargs = (
            dict(handwritten_launches=2, generated_launches=2, kernel_scope=False)
            if train
            else {}
        )
        if generated:
            return autograd_case(inputs, active, forward, gold, **kwargs)
        count = torch.tensor([n * spatial], device="cuda", dtype=torch.int32)

        def backward(xs, ys, dy):
            x, w, _ = xs[:3]
            if not train:
                bn = import_module("flag_gems.ops.batch_norm")
                return bn.native_batch_norm_backward(
                    dy[0], x, w, save_mean=xs[3], save_invstd=xs[4], train=False
                )
            reduce = import_module(
                "flag_gems.ops.batch_norm_backward_reduce"
            ).batch_norm_backward_reduce
            apply = import_module(
                "flag_gems.ops.batch_norm_backward_elemt"
            ).batch_norm_backward_elemt
            a, b, dw, db = reduce(dy[0], x, ys[1], ys[2], w, True, True, True)
            dx = apply(dy[0], x, ys[1], ys[2], w, a, b, count)
            return dx, dw, db

        return Case(inputs, active, forward, gold, backward, **kwargs)
    if op in CUDNN:
        if op == "cudnn_bn_nvidia":
            shape = (3, 5, 1027) if tail else (4, 8, 1024)
        elif op == "cudnn_bn_nvidia_loop":
            shape = (3, 5, 4099) if tail else (8, 8, 2048)
        elif op == "cudnn_bn_nvidia_split":
            shape = (9, 5, 4099) if tail else (16, 8, 4096)
        elif "large" in op:
            shape = (3, 5, 7, 113) if tail else (8, 8, 16, 64)
        else:
            shape = (3, 5, 2, 17) if tail else (4, 8, 2, 128)
        train = "eval" not in op
        c = shape[1]
        # The FP32 anchored mean is poorly conditioned for a near-zero
        # population mean. Also exercise that regime in reference_issues.
        x = rand(*shape)
        if train:
            x = x + 0.5

        def parameter():
            t = rand(c)
            return t.float() if x.dtype == torch.float16 else t

        inputs = {
            "x": x,
            "w": parameter(),
            "b": parameter(),
            "rm": parameter(),
            "rv": parameter().abs() + 0.5,
        }
        target = "flag_gems.ops.cudnn_batch_norm"
        if op in NVIDIA or (op.endswith("_double") and train and not generated):
            # NVIDIA uses the generic primal with its own FP64 backward.
            target = "flag_gems.runtime.backend._nvidia.ops.cudnn_batch_norm"
        mod = import_module(target)
        fn = mod.cudnn_batch_norm_vtc if generated else mod.cudnn_batch_norm

        def forward(x, w, b, rm, rv):
            if train:
                rm, rv = rm.clone(), rv.clone()
            y, m, r, reserve = fn(x, w, b, rm, rv, train, momentum, eps)
            assert not reserve.numel()
            return (y, m, r, rm, rv) if train else y

        def gold(x, w, b, rm, rv):
            if train:
                rm, rv = rm.clone(), rv.clone()
            y, m, r = torch.native_batch_norm(x, w, b, rm, rv, train, momentum, eps)
            return (y, m, r, rm, rv) if train else y

        if op == "cudnn_bn_nvidia_split":
            return autograd_case(
                inputs,
                ("x", "w", "b"),
                forward,
                gold,
                generated_launches=2,
                replay_launches=1,
            )
        large = "large" in op
        return autograd_case(
            inputs,
            ("x", "w", "b"),
            forward,
            gold,
            generated_launches=3 if large else 1,
            replay_launches=2 if large else 0,
            handwritten_launches=2 if op == "cudnn_bn_large_double" else 1,
        )
    split = op == "batch_no_update_split"
    if op == "batch_update_split":
        shape = (17, 5, 1027) if tail else (32, 8, 1024)
    elif split:
        shape = (2, 5, 4099) if tail else (4, 8, 8192)
    else:
        shape = (3, 5, 2, 17) if tail else (8, 16, 64)
    c = shape[1]
    name, api = ENTRIES[op]
    mod = import_module("flag_gems.ops." + name)
    fn = getattr(mod, api + ("_vtc" if generated else ""))
    training = op in FUNCTIONAL or op in (
        "batch_norm",
        "batch_index",
        "batch_functional",
        "batch_update",
    )
    has_flag = op in ("batch_norm", "batch_eval", "batch_index", "batch_functional")
    inputs = {
        "x": rand(*shape),
        "w": rand(c),
        "b": rand(c),
        "rm": rand(c),
        "rv": rand(c).abs() + 0.5,
    }
    active = ("x", "w", "b")

    def forward(x, w, b, rm, rv):
        # Running statistics are part of the result in training.
        # Each invocation starts at the same incoming state.
        if training and op not in FUNCTIONAL:
            rm, rv = rm.clone(), rv.clone()
        args = (training, momentum, eps) if has_flag else (momentum, eps)
        y, *aux = fn(x, w, b, rm, rv, *args)
        if op in FUNCTIONAL:
            return y, aux[0], aux[1], aux[3], aux[4]
        if training:
            return y, aux[0], aux[1], rm, rv
        return y

    def gold(x, w, b, rm, rv):
        if training:
            rm, rv = rm.clone(), rv.clone()
        y, m, r = torch.native_batch_norm(x, w, b, rm, rv, training, momentum, eps)
        return (y, m, r, rm, rv) if training else y

    if generated or op == "batch_legit_eval":
        if op == "batch_update_split":
            return autograd_case(
                inputs, active, forward, gold, generated_launches=2, replay_launches=1
            )
        return autograd_case(inputs, active, forward, gold)

    def backward(xs, ys, dy):
        x, w, _, mu, var = xs
        if op.startswith("batch_no_update"):
            fn = import_module(
                "flag_gems.ops.batch_norm_no_update_backward"
            ).batch_norm_no_update_backward
            return fn(dy[0], x, w, mu, var, eps)
        m, r = ys[1:3] if training else (None, None)
        mask = (True, True, True)
        if op == "batch_index":
            fn = import_module(
                "flag_gems.ops._batch_norm_impl_index_backward"
            )._batch_norm_impl_index_backward
            return fn(0, x, dy[0], w, mu, var, m, r, training, eps, mask)
        bn = import_module("flag_gems.ops.batch_norm")
        fn = (
            bn.batch_norm_backward
            if op in ("batch_norm", "batch_eval")
            else bn.native_batch_norm_backward
        )
        return fn(dy[0], x, w, mu, var, m, r, training, eps, mask)

    return Case(
        inputs, active, forward, gold, backward, handwritten_launches=2 if split else 1
    )
