"""Input and affine gradients. Returned means and inverse scales are passive."""

if __package__:
    from .contracts import Case, autograd_case
else:
    from contracts import Case, autograd_case

LAYER = (
    "layer_multiline",
    "layer_multiline_none",
    "layer_row",
    "layer_row_large",
    "layer_loop",
    "layer_loop_x",
)
GROUP = (
    "group_norm",
    "group_norm_x",
    "group_norm_large",
    "native_group_norm",
    "native_group_norm_none",
    "native_group_norm_large",
)
POST = ("post_layer_norm", "post_layer_norm_loop", "post_layer_norm_loop_all")
INSTANCE = (
    "instance_multiline",
    "instance_multiline_affine",
    "instance_row",
    "instance_row_affine",
    "instance_loop",
    "instance_loop_affine",
    "instance_eval",
)
TE = ("te_rmsnorm", "te_rmsnorm_tall", "te_rmsnorm_loop")
OPS = (*TE, *LAYER, *GROUP, *POST, *INSTANCE)


def make(op, config, rand, generated):
    import torch
    from importlib import import_module

    tail = config == "tail"
    eps = 1e-4
    if op in TE:
        mod = import_module("flag_gems.ops.te_rmsnorm")
        if op == "te_rmsnorm":
            shape = (2, 3, 97) if tail else (16, 1024)
        elif op == "te_rmsnorm_tall":
            shape = (2051, 73) if tail else (4096, 128)
        else:
            shape = (3, 32771) if tail else (4, 65536)
        centered = op != "te_rmsnorm"
        inputs = {"x": rand(*shape), "w": rand(shape[-1])}

        def forward(x, w):
            y, amax, r = mod.te_rmsnorm_fwd(x, w, eps, zero_centered_gamma=centered)
            assert amax is None
            return y, r

        def gold(x, w):
            r = (x.square().mean(-1, keepdim=True) + eps).rsqrt()
            return x * r * (w + int(centered)), r.flatten()

        def backward(xs, ys, dy):
            x, w = xs
            if generated:
                return mod.te_rmsnorm_bwd_vtc(
                    dy[0], x, ys[1], w, zero_centered_gamma=centered, eps=eps
                )
            return mod.te_rmsnorm_bwd(dy[0], x, ys[1], w, zero_centered_gamma=centered)

        return Case(
            inputs,
            tuple(inputs),
            forward,
            gold,
            backward,
            handwritten_launches=3 if op == "te_rmsnorm_tall" else 2,
        )

    if op in INSTANCE:
        mod = import_module("flag_gems.fused.instance_norm")
        train = op != "instance_eval"
        if op.startswith("instance_loop"):
            shape = (2, 3, 4099) if tail else (4, 4, 8192)
        elif op.startswith("instance_row"):
            shape = (2, 3, 513) if tail else (4, 8, 1024)
        else:
            shape = (2, 3, 73) if tail else (4, 8, 128)
        c = shape[1]
        inputs = {"x": rand(*shape)}
        affine = op.endswith("_affine") or not train
        if affine:
            inputs.update(w=rand(c), b=rand(c))
        active = tuple(inputs)
        if not train:
            inputs.update(rm=rand(c), rv=rand(c).abs() + 0.5)

        def forward(x, w=None, b=None, rm=None, rv=None):
            fn = mod.instance_norm_vtc if generated else mod.instance_norm
            return fn(x, w, b, rm, rv, train, 0.1, eps)

        def gold(x, w=None, b=None, rm=None, rv=None):
            return torch.nn.functional.instance_norm(x, rm, rv, w, b, train, 0.1, eps)

        if train or generated:
            return autograd_case(
                inputs,
                active,
                forward,
                gold,
                handwritten_launches=2 if train and affine else 1,
            )
        # InstanceNorm.backward in the snapshot assumes training even for
        # fixed statistics. Use the library's equivalent fixed-statistics
        # kernel, documented in integrations.csv and reference_issues.py.
        bn = import_module("flag_gems.ops.batch_norm")

        def backward(xs, ys, dy):
            return bn.native_batch_norm_backward(
                dy[0],
                xs[0],
                xs[1],
                xs[3],
                xs[4],
                train=False,
                eps=eps,
                output_mask=(True, True, True),
            )

        return Case(inputs, active, forward, gold, backward)

    if op in POST:
        mod = import_module("flag_gems.fused.post_layer_norm_residual")
        if op == "post_layer_norm":
            shape = (67, 73) if tail else (32, 512)
        elif op == "post_layer_norm_loop":
            shape = (2, 4099) if tail else (2, 8192)
        else:
            shape = (7, 4099) if tail else (16, 8192)
        inputs = {
            "x": rand(*shape),
            "residual": rand(*shape),
            "w": rand(shape[-1]),
            "b": rand(shape[-1]),
        }

        def forward(x, res, w, b):
            fn = (
                mod.post_layer_norm_residual_vtc
                if generated
                else mod.post_layer_norm_residual
            )
            return fn(x, res, shape[-1:], w, b, eps)

        def gold(x, res, w, b):
            return torch.layer_norm(x, shape[-1:], w, b, eps) + res

        return autograd_case(
            inputs,
            tuple(inputs),
            forward,
            gold,
            handwritten_launches=2 if op.endswith("_all") else 1,
        )
    if op in GROUP:
        mod = import_module("flag_gems.ops.groupnorm")
        native = op.startswith("native")
        large = op.endswith("_large")
        if large:
            n, c, hw, groups = (7, 16, 73, 4) if tail else (16, 32, 128, 8)
        else:
            n, c, hw, groups = (3, 8, 13, 2) if tail else (4, 16, 64, 4)
        sizes = (n, c, hw, groups)
        inputs = {"x": rand(n, c, hw)}
        if not op.endswith("_none"):
            inputs.update(w=rand(c), b=rand(c))
        active = ("x",) if op.endswith("_x") else tuple(inputs)
        mask = tuple(k in active for k in ("x", "w", "b"))
        if native:
            src = import_module("flag_gems.ops.native_group_norm")
            fn = src.native_group_norm_vtc if generated else src.native_group_norm
        else:
            fn = mod.group_norm

        def forward(x, w=None, b=None):
            return fn(x, w, b, *sizes, eps)

        def gold(x, w=None, b=None):
            return torch.native_group_norm(x, w, b, *sizes, eps)

        if native and generated:
            return autograd_case(inputs, active, forward, gold)

        def backward(xs, ys, dy):
            x, w, b = (xs + (None, None))[:3]
            if generated:
                gs = mod.group_norm_primal_vjp(
                    dy[0], x, ys[1], ys[2], w, b, *sizes, mask, eps
                )
            else:
                gs = mod.group_norm_backward(dy[0], x, ys[1], ys[2], w, *sizes, mask)
            return tuple(v for v, m in zip(gs, mask) if m)

        return Case(
            inputs,
            active,
            forward,
            gold,
            backward,
            handwritten_launches=4 if large else 1,
        )
    if op in LAYER:
        mod = import_module("flag_gems.ops.layernorm")
        if op.startswith("layer_multiline"):
            shape = (67, 73) if tail else (128, 128)
        elif op == "layer_row":
            shape = (7, 513) if tail else (16, 1024)
        elif op == "layer_row_large":
            shape = (37, 513) if tail else (128, 1024)
        elif op == "layer_loop":
            shape = (2, 4099) if tail else (2, 8192)
        else:
            shape = (7, 4099) if tail else (16, 8192)
        suffix = shape[-1:]
        inputs = {"x": rand(*shape)}
        if not op.endswith("_none"):
            inputs.update(w=rand(*suffix), b=rand(*suffix))
        active = ("x",) if op.endswith("_x") else tuple(inputs)
        mask = tuple(n in active for n in ("x", "w", "b"))

        def forward(x, w=None, b=None):
            fn = mod.layer_norm_vtc if generated else mod.layer_norm
            return fn(x, suffix, w, b, eps)

        def gold(x, w=None, b=None):
            y, mu, r = torch.native_layer_norm(x, suffix, w, b, eps)
            return y, mu.flatten(), r.flatten()

        if generated:
            return autograd_case(inputs, active, forward, gold)

        def backward(xs, ys, dy):
            x, w, b = (xs + (None, None))[:3]
            grads = mod.layer_norm_backward(dy[0], x, suffix, ys[1], ys[2], w, b, mask)
            return tuple(v for v, m in zip(grads, mask) if m)

        return Case(
            inputs,
            active,
            forward,
            gold,
            backward,
            handwritten_launches=2 if op == "layer_row_large" else 1,
        )

    raise KeyError(op)
