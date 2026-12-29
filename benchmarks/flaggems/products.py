"""Vector products, including real component views for complex autograd."""

if __package__:
    from .contracts import Case, autograd_case
else:
    from contracts import Case, autograd_case

CROSS = (
    "cross",
    "cross_strided",
    "cross_3d",
    "cross_broadcast",
    "cross_complex_strided",
    "cross_complex_3d",
    "cross_complex_broadcast",
    "cross_complex",
    "cross_complex_unpacked",
)
MUL = (
    "mul",
    "mul_2d",
    "mul_nd",
    "mul_runtime",
    "mul_complex",
    "mul_complex_runtime",
    "mul_scalar",
)
HOPPER_MUL = (
    "hopper_mul_head",
    "hopper_mul_plane",
    "hopper_mul",
    "hopper_mul_scalar",
    "hopper_mul_2d",
)
HADAMARD = {
    "hadamard_1d": (7, 64),
    "hadamard_2d": (5, 1024),
    "hadamard_1d_native": (5, 64),
    "hadamard_256_1d_native": (3, 256),
    "hadamard_256_4row_native": (7, 256),
    "hadamard_512_1d_native": (7, 512),
    "hadamard_2d_native": (7, 1024),
}
OPS = (
    "vdot",
    "vdot_staged",
    "vdot_complex",
    *HADAMARD,
    "cartesian_prod",
    "cartesian_prod_generic",
    "flip",
    *CROSS,
    *MUL,
    *HOPPER_MUL,
)


def frozen_mul_backward():
    from flag_gems.ops.mul import mul_backward

    if __package__:
        from .compat import explicit_tuples
    else:
        from compat import explicit_tuples
    return explicit_tuples(mul_backward, "_mul_backward_kernel")


def make(op, config, rand, generated):
    import torch
    import flag_gems as fg

    if op.startswith("vdot"):
        n = 1031 if config == "tail" else 65536
        complex_input = op == "vdot_complex"
        shape = (n, 2) if complex_input else (n,)
        x = rand(*shape)
        y = rand(*shape) + 0.5 * x

        def apply(fn, a, b):
            if complex_input:
                return torch.view_as_real(
                    fn(torch.view_as_complex(a), torch.view_as_complex(b))
                )
            return fn(a, b)

        return autograd_case(
            {"x": x, "y": y},
            ("x", "y"),
            lambda a, b: apply(fg.vdot, a, b),
            lambda a, b: apply(torch.vdot, a, b),
            generated_launches=1 if op == "vdot" else 2,
        )

    if op in HADAMARD:
        from importlib import import_module

        mod = import_module("flag_gems.ops.hadamard_transform")
        rows, n = HADAMARD[op]
        if config == "dense":
            rows = 2 if op == "hadamard_256_1d_native" else 128
        scale = 0.125

        def gold(x):
            # Independent Sylvester matrix, formed only on the FP64 CPU.
            h = x.new_ones((1, 1))
            while h.shape[0] < n:
                h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)), 0)
            return (x @ h) * scale

        transform = mod.hadamard_transform_vtc if generated else mod.hadamard_transform
        return autograd_case(
            {"x": rand(rows, n)}, ("x",), lambda a: transform(a, scale), gold
        )

    if op == "flip":
        x = rand(7, 13, 41) if config == "tail" else rand(16, 64, 256)
        return autograd_case(
            {"x": x},
            ("x",),
            lambda v: fg.flip(v, (0, -1)),
            lambda v: torch.flip(v, (0, -1)),
        )
    if op.startswith("cartesian_prod"):
        if op.endswith("generic"):
            shape = (3, 2, 2, 2, 1, 2, 2, 2, 2) if config == "tail" else (2,) * 10
        else:
            shape = (11, 5, 17) if config == "tail" else (16, 16, 16)
        args = {f"x{i}": rand(n) for i, n in enumerate(shape)}
        if (
            op.endswith("generic")
            and not generated
            and args["x0"].dtype == torch.float32
        ):
            from types import SimpleNamespace
            from flag_gems.ops.cartesian_prod import _CartesianProd

            def widened(xs, ys, dy):
                # The public hand callback selects accumulator precision
                # from the seed. Use the same FP64 scatter as the fork and
                # include both boundary casts in full-backward timing.
                ctx = SimpleNamespace(
                    n=len(xs),
                    sizes=shape,
                    needs_input_grad=(False, False) + (True,) * len(xs),
                )
                grads = _CartesianProd.backward(ctx, dy[0].double())[2:]
                return tuple(t.float() for t in grads)

            return Case(
                args, tuple(args), fg.cartesian_prod, torch.cartesian_prod, widened
            )
        return autograd_case(args, tuple(args), fg.cartesian_prod, torch.cartesian_prod)
    if op in HOPPER_MUL:
        from importlib import import_module

        mod = import_module("flag_gems.runtime.backend._nvidia.hopper.ops.mul")
        if op in ("hopper_mul_head", "hopper_mul_plane"):
            # Use the actual source's autograd node. Its public dispatcher
            # restricts the fast path to a different Triton build.
            m = 1031 if config == "tail" else 2048
            x = (
                rand(16, m, 64).transpose(0, 1)
                if op.endswith("plane")
                else rand(m, 16, 64)
            )
            return autograd_case(
                {"x": x, "w": rand(m, 1, 64)}, ("x", "w"), mod._Heads.apply, torch.mul
            )
        if op == "hopper_mul_scalar":
            x = rand(1031 if config == "tail" else 65536)
            if not generated:
                hand = frozen_mul_backward()

            def backward(xs, ys, dy):
                if generated:
                    return mod.hopper_scalar_vjp(dy[0], xs[0], -0.625)
                return hand(dy[0], *xs, (True, False))[0]

            return Case(
                {"x": x, "y": x.new_tensor(-0.625)},
                ("x",),
                lambda x, y: mod.mul(x, -0.625),
                torch.mul,
                backward,
            )
        if op == "hopper_mul_2d":
            m, n = (257, 257) if config == "tail" else (512, 512)
            x, y = rand(m, 1), rand(1, n)
        else:
            m, n = (67, 73) if config == "tail" else (512, 256)
            x, y = rand(m, n), rand(m, n)
        if generated:
            return autograd_case({"x": x, "y": y}, ("x", "y"), mod.mul, torch.mul)
        hand = frozen_mul_backward()
        return Case(
            {"x": x, "y": y},
            ("x", "y"),
            mod.mul,
            torch.mul,
            lambda xs, ys, dy: hand(dy[0], *xs),
        )
    if op in MUL:
        from flag_gems.ops import mul as forward_mul

        if generated:
            from flag_gems.ops.mul import mul_backward
        else:
            mul_backward = frozen_mul_backward()
        scalar = op.endswith("scalar")
        is_complex = "complex" in op
        runtime = op.endswith("runtime")
        m, n = (67, 73) if config == "tail" else (512, 256)
        shape1, shape2 = (m, n), (m, n)
        if op == "mul_2d":
            shape1, shape2 = (m, 1), (1, n)
        if op in ("mul_nd", "mul_runtime", "mul_complex", "mul_complex_runtime"):
            shape1 = (7, 13, 41) if config == "tail" else (16, 64, 32)
            shape2 = (1, shape1[1], 1)
        extra = (2,) if is_complex else ()
        args = {"x": rand(*shape1, *extra), "y": rand(*shape2, *extra)}
        if scalar:
            # The frozen tensor backward also covers a passive scalar.
            # Keep the host scalar for the actual specialized forward.
            args["y"] = args["x"].new_tensor(-0.625)
            if generated:
                from flag_gems.ops.mul import mul_scalar_primal_vjp

            def scalar_vjp(xs, ys, dy):
                if generated:
                    return mul_scalar_primal_vjp(dy[0], xs[0], -0.625)
                return mul_backward(dy[0], *xs, (True, False))[0]

            return Case(
                args, ("x",), lambda x, y: forward_mul(x, -0.625), torch.mul, scalar_vjp
            )

        def as_value(x):
            return torch.view_as_complex(x) if is_complex else x

        def as_parts(x):
            return torch.view_as_real(x) if is_complex else x

        if runtime:
            # Prepack the shape and strides off the timed path, just as
            # the constexpr variant passes them as launch metadata.
            sx = tuple(args["x"].stride()[:3])
            sy = (0, args["y"].stride(1), 0)
            layout = (sx + sx + sy + sy + sx + sx) if is_complex else (sx + sy + sx)
            args["meta"] = torch.tensor(shape1 + layout, dtype=torch.int64)
            if args["x"].dtype != torch.float32:
                args["expanded"] = torch.tensor(
                    shape1 + sx + sx + sx, dtype=torch.int64
                )

        def forward(x, y, meta=None, expanded=None):
            if not runtime:
                return as_parts(forward_mul(as_value(x), as_value(y)))
            from flag_gems.ops.mul import (
                mul_generic_nd_runtime_meta_kernel,
                mul_complex_generic_nd_runtime_meta_kernel,
            )

            z = torch.empty_like(x)
            if is_complex:
                fn = mul_complex_generic_nd_runtime_meta_kernel
                operands = (*x.unbind(-1), *y.unbind(-1), *z.unbind(-1))
                opts = dict(dtype="complex64")
            else:
                fn = mul_generic_nd_runtime_meta_kernel
                operands = (x, y, z)
                opts = dict(dtype=str(x.dtype).split(".")[-1], IS_BOOL=False)
            count = as_value(x).numel()
            fn[lambda meta: ((count + meta["BLOCK_SIZE"] - 1) // meta["BLOCK_SIZE"],)](
                *operands, meta, count, NDIM=3, **opts
            )
            return z

        def backward(xs, ys, dy):
            a, b = map(as_value, xs[:2])
            g = as_value(dy[0])
            if runtime and generated:
                from flag_gems.ops.mul import mul_primal_vjp

                grads = mul_primal_vjp(g, a, b, runtime_meta=xs[-1])
            else:
                grads = mul_backward(g, a, b)
            return tuple(map(as_parts, grads))

        return Case(
            args,
            ("x", "y"),
            forward,
            lambda x, y, meta=None, expanded=None: as_parts(as_value(x) * as_value(y)),
            backward,
            kernel_scope=op == "mul" or args["x"].dtype == torch.float32,
            postprocess=(
                (
                    ("sum_dim_kernel_inner", "sum_dim_kernel_non_inner")
                    if op == "mul_2d"
                    else ("_copy_value_kernel_rank_3", "sum_dim_kernel")
                )
                if op in ("mul_2d", "mul_nd", "mul_runtime")
                and args["x"].dtype != torch.float32
                else ()
            ),
        )
    if op in CROSS:
        from flag_gems.ops.linalg_cross import linalg_cross_backward

        complex_input = op.startswith("cross_complex")
        packed = op != "cross_complex_unpacked"
        n, k = (263, 41) if config == "tail" else (4096, 256)
        dim = -1
        a = b = (n, 3)
        if op.endswith("strided"):
            a = b = (3, n)
            dim = 0
        elif op.endswith("3d"):
            a = b = (7, 3, k)
            dim = 1
        elif op.endswith("broadcast"):
            a = (1, 3)
        suffix = (2,) if complex_input else ()
        inputs = {"x": rand(*a, *suffix), "y": rand(*b, *suffix)}

        def to_point(x):
            return torch.view_as_complex(x) if complex_input else x

        def to_parts(x):
            return torch.view_as_real(x) if complex_input else x

        def forward(x, y):
            if packed:
                return to_parts(fg.linalg_cross(to_point(x), to_point(y), dim=dim))
            from flag_gems.ops.linalg_cross import _linalg_cross_complex_kernel

            result = torch.empty_like(x)
            _linalg_cross_complex_kernel[((n + 255) // 256,)](x, y, result, n, 256)
            return result

        def reference(x, y):
            return to_parts(torch.linalg.cross(to_point(x), to_point(y), dim=dim))

        def backward(xs, ys, dy):
            x, y, g = map(to_point, (*xs, dy[0]))
            if generated and not packed:
                from flag_gems.ops.linalg_cross import linalg_cross_unpacked_vjp

                grads = linalg_cross_unpacked_vjp(g, x, y)
            else:
                grads = linalg_cross_backward(g, x, y, dim)
            return tuple(map(to_parts, grads))

        return Case(
            inputs,
            tuple(inputs),
            forward,
            reference,
            backward,
            handwritten_launches=1 + int(complex_input) + int(a != b),
            kernel_scope=inputs["x"].dtype == torch.float32,
        )
    raise KeyError(op)
