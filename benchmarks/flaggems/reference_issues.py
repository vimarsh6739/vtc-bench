"""Reproduce suspected library issues on the frozen checkout alone."""

import os
from pathlib import Path
import sys


def exact_nearest(fg, dim):
    import torch
    import torch.nn.functional as F

    # Resize a unique row of three pixels to five. Powers of two make every
    # possible subset of incoming gradient elements distinguishable.
    shape = (1, 1) + (1,) * (dim - 1) + (3,)
    size = (1,) * (dim - 1) + (5,)
    x = torch.arange(3.0, dtype=torch.float64).reshape(shape).requires_grad_()
    dy = torch.tensor([1.0, 2.0, 4.0, 8.0, 16.0], dtype=torch.float64).reshape(
        1, 1, *size
    )
    op = f"_upsample_nearest_exact{dim}d"
    primal = getattr(fg, op)(x.detach().float().cuda(), size)
    hand = getattr(fg, op + "_backward")(dy.float().cuda(), size, shape)
    print(op)
    print("FlagGems", primal.flatten().tolist(), hand.flatten().tolist())
    hits = []
    for mode in ("nearest", "nearest-exact"):
        y = F.interpolate(x, size=size, mode=mode)
        (dx,) = torch.autograd.grad(y, x, dy)
        print(mode, y.flatten().tolist(), dx.flatten().tolist())
        hits.append((torch.equal(y, primal.cpu()), torch.equal(dx, hand.cpu())))
    expected = [(True, dim == 2), (False, dim == 1)]
    if hits != expected:
        raise AssertionError(f"Unexpected agreement for (forward, backward): {hits}")


def pool_ceil():
    import torch
    import torch.nn.functional as F
    from flag_gems.ops.avg_pool2d import avg_pool2d, avg_pool2d_backward

    x = torch.ones((1, 1, 4, 4), device="cuda")
    ref = x.cpu().double().requires_grad_()
    args = (3, 2, 0, True, True, None)
    out = avg_pool2d(x, *args)
    gold = F.avg_pool2d(ref, *args)
    g = torch.ones_like(out)
    dx = avg_pool2d_backward(g, x, *args)
    (expected,) = torch.autograd.grad(gold, ref, g.double().cpu())
    print("avg_pool2d ceil_mode, count_include_pad, no explicit padding")
    print("FlagGems", out.flatten().tolist(), dx.flatten()[-1].item())
    print("FP64", gold.flatten().tolist(), expected.flatten()[-1].item())
    torch.testing.assert_close(
        out.cpu().flatten(), torch.tensor([1.0, 2 / 3, 2 / 3, 4 / 9])
    )
    torch.testing.assert_close(gold, torch.ones_like(gold))
    torch.testing.assert_close(dx.cpu().flatten()[-1], torch.tensor(1 / 9))
    assert expected.flatten()[-1].item() == 0.25


def sinc_cancellation(fg):
    import torch

    # Reproduce the benchmark's tail shape, random draw and upstream seed.
    x = torch.randn((67, 73), generator=torch.Generator().manual_seed(42))
    x[0, :3] = torch.tensor([0.0, 0.5, -0.5])
    ref = x.double().requires_grad_()
    dy = torch.randn(x.shape, generator=torch.Generator().manual_seed(43))
    (want,) = torch.autograd.grad(torch.sinc(ref), ref, dy.double())
    got = fg.sinc_backward(dy.cuda(), x.cuda()).cpu().double()
    delta = (got - want).abs()
    j = delta.argmax()
    peak = delta.max() / want.abs().max()
    print(
        "sinc, max error at x",
        x.flatten()[j].item(),
        "FlagGems",
        got.flatten()[j].item(),
        "FP64",
        want.flatten()[j].item(),
        "normalized peak",
        peak.item(),
    )


def im2col_coverage():
    import torch
    import triton
    from flag_gems.ops.im2col import im2col_kernel as op

    x = torch.ones((1, 6, 11, 17), device="cuda")
    shape = (1, 54, 187)
    ref = torch.nn.functional.unfold(x.cpu().double(), (3, 3), padding=1)
    # The reference fixes these two tile dimensions before tuning.
    grid = (triton.cdiv(54, 64), triton.cdiv(187, 128))
    for config in op.fn.configs:
        y = torch.full(shape, float("nan"), device=x.device)
        op.jit_function[grid](
            x,
            y,
            *x.shape,
            3,
            3,
            1,
            1,
            1,
            1,
            1,
            1,
            11,
            17,
            54,
            187,
            grid[0],
            **config.all_kwargs(),
        )
        cols = y.cpu().double()
        written = ~torch.isnan(cols)
        torch.testing.assert_close(cols[written], ref[written])
        print("im2col", config.kwargs, "unwritten", int((~written).sum()))


def margin_at_zero(fg):
    import torch
    import torch.nn.functional as F

    grad = torch.tensor([3.0, 4.0, 2.0])
    for name, fn, dtype, device in (
        ("FlagGems", fg.margin_ranking_loss, torch.float32, "cuda"),
        ("FP64", F.margin_ranking_loss, torch.float64, "cpu"),
    ):
        xs = tuple(
            torch.tensor(v, device=device, dtype=dtype, requires_grad=True)
            for v in ([1.0, -1.0, 1.5], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
        )
        z = fn(*xs, margin=1.0, reduction="none")
        gs = torch.autograd.grad(z, xs, grad.to(device=device, dtype=dtype))
        print("margin", name, z.tolist(), [d.tolist() for d in gs])


def product_rounding():
    from flag_gems.ops.prod import prod
    import torch

    torch.manual_seed(42)
    x = 1.0 + 0.01 * torch.randn(7, 487)
    x[::2, 0] *= -1
    expected = x.double().prod()
    training = prod(x.cuda().requires_grad_())
    raw = prod(x.cuda())
    for name, z in (("raw", raw), ("training", training)):
        print(
            "Product",
            name,
            z.item(),
            "FP64",
            expected.item(),
            "relative error",
            abs(z.item() / expected.item() - 1),
        )


def std_mean_quantization():
    import torch

    torch.manual_seed(42)
    x = (torch.randn((128, 1024)).half() + 0.5).double().requires_grad_()
    result = torch.std_mean(x, dim=None, correction=0.5, keepdim=True)
    rng = torch.Generator().manual_seed(43)
    seeds = tuple(torch.randn(y.shape, generator=rng).half().double() for y in result)
    (g,) = torch.autograd.grad(result, x, seeds)
    for scale in (1, 32):
        rounded = (scale * g).half().double() / scale
        print(
            "FP16 std_mean",
            scale,
            "quantization floor",
            ((g - rounded).norm() / g.norm()).item(),
        )


def padded_group():
    import torch
    from flag_gems.ops.groupnorm import group_norm

    for channels in (6, 8):
        x = torch.arange(channels * 5, device="cuda", dtype=torch.float32).view(
            1, channels, 5
        )
        y, m, _ = group_norm(x, None, None, 1, channels, 5, 2, 1e-5)
        ref, mu, _ = torch.native_group_norm(
            x.cpu().double(), None, None, 1, channels, 5, 2, 1e-5
        )
        print(
            "Channels",
            channels,
            "frozen mean",
            m.tolist(),
            "FP64",
            mu.tolist(),
            "output max error",
            (y.cpu() - ref).abs().max().item(),
        )
        assert torch.allclose(m.cpu(), mu.float()) == (channels == 8)


def tiny_instance():
    import torch
    from flag_gems.fused.instance_norm import instance_norm

    x = torch.tensor(
        [
            -0.42379650473594666,
            -0.4080934524536133,
            2.041978120803833,
            0.14847253262996674,
        ],
        dtype=torch.float32,
    ).view(2, 1, 2, 1)
    weight = torch.tensor([-1.0901578664779663], dtype=x.dtype)
    bias = torch.tensor([-1.2264976501464844], dtype=x.dtype)
    g = torch.tensor(
        [
            0.07044950872659683,
            -1.748374581336975,
            0.38813549280166626,
            1.4463247060775757,
        ],
        dtype=x.dtype,
    ).view_as(x)
    a = x.double().requires_grad_()
    r = torch.nn.functional.instance_norm(
        a, None, None, weight.double(), bias.double(), True, 0.1, 1e-5
    )
    (ref,) = torch.autograd.grad(r, a, g.double())
    b = x.cuda().requires_grad_()
    y = instance_norm(b, weight.cuda(), bias.cuda())
    (dx,) = torch.autograd.grad(y, b, g.cuda())
    err = (dx.cpu().double() - ref).abs()
    print("Two-element instance dX max error", err.max().item(), flush=True)
    assert not torch.allclose(dx.cpu().double(), ref, rtol=1.3e-6, atol=2e-4)


def eval_instance():
    import torch
    from flag_gems.fused.instance_norm import instance_norm
    from flag_gems.ops.batch_norm import native_batch_norm_backward

    torch.manual_seed(802)
    x = torch.randn(2, 3, 11, dtype=torch.float32)
    w, b, rm, rv = (torch.randn(3) for i in range(4))
    rv = rv.abs() + 0.5
    r = [a.double().requires_grad_() for a in (x, w, b)]
    target = torch.nn.functional.instance_norm(
        r[0], rm.double(), rv.double(), r[1], r[2], False, 0.1, 1e-4
    )
    vals = [a.cuda().requires_grad_() for a in (x, w, b)]
    y = instance_norm(*vals, rm.cuda(), rv.cuda(), False, 0.1, 1e-4)
    g = torch.randn_like(x)
    expect = torch.autograd.grad(target, r, g.double())
    got = torch.autograd.grad(y, vals, g.cuda())
    fixed = native_batch_norm_backward(
        g.cuda(),
        vals[0],
        vals[1],
        rm.cuda(),
        rv.cuda(),
        train=False,
        eps=1e-4,
        output_mask=(True, True, True),
    )
    torch.testing.assert_close(y.cpu(), target.float(), rtol=1e-5, atol=1e-6)
    for name, actual in (("instance", got), ("fixed-statistics batch", fixed)):
        norms = [
            float((v.cpu().double() - z).norm() / z.norm())
            for v, z in zip(actual, expect)
        ]
        print(name, "relative L2", norms, flush=True)
        if name == "instance":
            assert norms[0] > 1e-2 and max(norms[1:]) < 3e-6
        else:
            assert max(norms) < 3e-6


def centered_batch_statistics():
    import torch
    from flag_gems.ops.cudnn_batch_norm import cudnn_batch_norm

    torch.manual_seed(42)
    x = torch.randn(3, 5, 7, 113)
    w, b, rm, rv = (torch.randn(5) for _ in range(4))
    rv = rv.abs() + 0.5
    for offset in (0.0, 0.5):
        args = (x + offset, w, b, rm, rv)
        ref = torch.native_batch_norm(*(t.double() for t in args), True, 0.13, 1e-4)
        got = cudnn_batch_norm(*(t.cuda() for t in args), True, 0.13, 1e-4)
        errors = [
            (a.cpu().double() - z).norm().item() / z.norm().item()
            for a, z in zip(got, ref)
        ]
        diff = (got[1].cpu().double() - ref[1]).abs().max().item()
        print(
            "CUDNN-compatible primal",
            offset,
            "relative L2",
            errors,
            "mean max abs",
            diff,
            flush=True,
        )
        assert (errors[1] > 3e-6) == (offset == 0.0)
        assert max(errors[0], errors[2]) < 3e-6


def dot_cancellation():
    import torch
    from flag_gems.ops.dot import dot
    from flag_gems.ops.dot_backward import dot_backward

    torch.manual_seed(42)
    x, y = torch.randn(3072), torch.randn(3072)
    a, b = x.double().requires_grad_(), y.double().requires_grad_()
    oracle = torch.dot(a, b)
    seed = torch.tensor(0.6875)
    target = torch.autograd.grad(oracle, (a, b), seed.double())
    value = dot(x.cuda(), y.cuda())
    actual = dot_backward(seed.cuda(), x.cuda(), y.cuda())
    relative = (value.cpu().double() - oracle).abs() / oracle.abs()
    print(
        "Signed 3072-element dot",
        value.item(),
        oracle.item(),
        "relative error",
        relative.item(),
        "condition number",
        ((a * b).abs().sum() / oracle.abs()).item(),
        flush=True,
    )
    for got, want in zip(actual, target):
        torch.testing.assert_close(got.cpu(), want.float(), rtol=1e-6, atol=1e-7)


def strided_base_mask():
    from importlib import import_module
    import torch

    mod = import_module("flag_gems.ops.as_strided_scatter")
    x = torch.arange(8, dtype=torch.float64, requires_grad=True)
    src = torch.arange(3, dtype=torch.float64, requires_grad=True)
    seed = torch.arange(1, 9, dtype=torch.float64)
    args = (x, src, (3,), (2,), 1)
    out = torch.as_strided_scatter(*args)
    separate = x.clone()
    separate.as_strided(*args[2:]).copy_(src)
    torch.testing.assert_close(out, separate)
    native = torch.autograd.grad(out, (x, src), seed)
    exact = torch.autograd.grad(separate, (x, src), seed)
    a, b = x.detach().cuda().requires_grad_(), src.detach().cuda().requires_grad_()
    y = mod.as_strided_scatter(a, b, *args[2:])
    torch.testing.assert_close(y.cpu(), out)
    from compat import explicit_tuples

    backward = explicit_tuples(
        mod.as_strided_scatter_backward, "as_strided_scatter_backward_kernel"
    )
    ref = backward(seed.cuda(), a, b, *args[2:])
    print(
        "as_strided_scatter base",
        ref[0].cpu().tolist(),
        "native",
        native[0].tolist(),
        "clone and copy",
        exact[0].tolist(),
    )
    for i in range(x.numel()):
        # Independent central difference for a unit perturbation of a linear map.
        e = torch.zeros_like(x)
        e[i] = 1
        delta = torch.as_strided_scatter(x + e, *args[1:]) - torch.as_strided_scatter(
            x - e, *args[1:]
        )
        torch.testing.assert_close((delta @ seed) / 2, exact[0][i])
    for ds in (ref[1].cpu(), native[1]):
        torch.testing.assert_close(ds, exact[1])


def condensed_tail(fg):
    import torch

    x = torch.zeros(2, 1025, device="cuda")
    x[1, -1] = 3.0
    for power in (1.0, 2.0, 3.0):
        y = fg.pdist(x, p=power)
        explicit = fg._pdist_forward(x, power)
        want = torch.pdist(x.double().cpu(), p=power)
        print(
            "pdist",
            power,
            "public",
            y.item(),
            "ATen schema",
            explicit.item(),
            "FP64",
            want.item(),
        )
        torch.testing.assert_close(explicit.cpu(), want.float())
        torch.testing.assert_close(want, torch.tensor([3.0], dtype=torch.float64))
        torch.testing.assert_close(y, torch.zeros_like(y))


def nearest3d_window(fg):
    """One missing source voxel in a nonintegral height expansion."""
    import torch
    import torch.nn.functional as F

    x = torch.arange(9, dtype=torch.double).reshape(1, 1, 1, 9, 1).requires_grad_()
    size = (1, 17, 1)
    out = F.interpolate(x, size=size, mode="nearest")
    g = torch.zeros_like(out)
    g[..., 3, 0] = 1
    (expected,) = torch.autograd.grad(out, x, g)
    actual = fg.upsample_nearest3d_backward(g.float().cuda(), size, x.shape)
    print(
        "3D nearest, output height 3, source 1",
        actual.flatten().tolist(),
        expected.flatten().tolist(),
    )
    assert out[..., 3, 0].item() == 1 and expected[..., 1, 0].item() == 1
    assert not actual.any()


def arcsinh_cancellation(fg):
    """Negative values can cancel completely in the frozen log formula."""
    import torch
    from importlib import import_module

    x = torch.tensor([-4096.0, 4096.0], device=fg.device)
    ref = x.cpu().double().asinh()
    assert torch.isfinite(ref).all()
    for name in ("arcsinh", "arcsinh_"):
        fn = getattr(import_module("flag_gems.ops." + name), name)
        raw = fn(x.clone()).cpu()
        print(name, "frozen", raw.tolist(), "FP64", ref.tolist())
        assert torch.isneginf(raw[0])
        torch.testing.assert_close(raw[1], ref[1].float())


def hypot_broadcast(fg):
    """A BF16 reduction can expose the rounding of individual contributions."""
    import torch

    torch.manual_seed(1)

    def rand(*shape):
        return torch.randn(*shape, 2, dtype=torch.bfloat16, device=fg.device)

    a = rand(2, 3, 5)[..., 0].contiguous()
    b = rand(1, 3, 1)[..., 0].contiguous()
    g = rand(2, 3, 5)[..., 1]

    def run(func, device, dtype):
        leaves = [
            v.to(device=device, dtype=dtype).detach().requires_grad_() for v in (a, b)
        ]
        out = func(*leaves)
        return (
            torch.autograd.grad(out, leaves, g.to(device=device, dtype=dtype))[1]
            .cpu()
            .double()
            .flatten()
        )

    actual = run(fg.hypot, fg.device, a.dtype)
    native = run(torch.hypot, fg.device, a.dtype)
    gold = run(torch.hypot, "cpu", torch.float64)
    for name, t in (("FlagGems", actual), ("native", native)):
        error = (t - gold).abs()
        print(name, t.tolist(), "relative L2", float(error.norm() / gold.norm()))
        assert error.norm() <= 0.008 * gold.norm()
        assert error.max() <= 0.016 * gold.abs().max()
    print("FP64", gold.tolist())


def ldexp_complex_exponent(fg):
    """For a complex mantissa a non-real scale needs a conjugate in the VJP."""
    import torch
    from importlib import import_module

    x = torch.tensor(
        [1.0 + 1.0j, -2.0 + 0.5j], device=fg.device, dtype=torch.complex128
    )
    g = torch.tensor([1.0 + 1.0j, -0.25 + 2.0j], device=fg.device, dtype=x.dtype)
    e = torch.tensor([1.0 - 0.5j, -2.0 + 0.75j], device=fg.device, dtype=x.dtype)
    a = x.cpu().requires_grad_()
    scale = torch.exp2(e.cpu())
    (gold,) = torch.autograd.grad(a * scale, a, g.cpu())
    torch.testing.assert_close(gold, g.cpu() * scale.conj(), rtol=1.0e-12, atol=1.0e-12)
    m = import_module("flag_gems.ops.ldexp_")
    val = m.ldexp_(x.clone(), e)
    torch.testing.assert_close(val.cpu(), a * scale, rtol=1.0e-12, atol=1.0e-12)
    if hasattr(m, "complex_double_vjp"):
        vjp = m.complex_double_vjp(g, e)
        torch.testing.assert_close(vjp.cpu(), gold, rtol=1.0e-12, atol=1.0e-12)
    else:
        vjp, _ = import_module("flag_gems.ops.ldexp").ldexp_backward(g, x, e)
        torch.testing.assert_close(
            vjp.cpu(), g.cpu() * scale, rtol=1.0e-12, atol=1.0e-12
        )
        assert not torch.allclose(vjp.cpu(), gold)
    print("computed", vjp.tolist(), "complex VJP", gold.tolist())


def fmod_multiples(fg):
    """Check the divisor VJP at two exactly representable multiples."""
    import torch

    x = torch.tensor([1.671875, 0.578125] * 8, device=fg.device, requires_grad=True)
    y = torch.tensor([0.8359375, -0.578125] * 8, device=fg.device, requires_grad=True)
    seed = torch.ones_like(x)
    a, b = (t.detach().cpu().double().requires_grad_() for t in (x, y))
    val = fg.fmod_tensor(x, y)
    ref = torch.fmod(a, b)
    torch.testing.assert_close(val.cpu(), ref.float(), rtol=0.0, atol=0.0)
    _, got = torch.autograd.grad(val, (x, y), seed)
    _, gold = torch.autograd.grad(ref, (a, b), seed.cpu().double())
    print("fmod divisor", got[:2].tolist(), "FP64", gold[:2].tolist())
    from importlib import import_module

    if hasattr(import_module("flag_gems.ops.fmod"), "scalar_value_vjp"):
        torch.testing.assert_close(got.cpu(), gold.float(), rtol=0.0, atol=0.0)
    else:
        assert not torch.equal(got.cpu(), gold.float())


def division_broadcast(fg):
    """Compare the denominator reduction to FP64, rounded once to BF16."""
    import torch

    bad = []
    for seed in [0, 1, 2, 3, 4, 5, 145]:
        torch.manual_seed(seed)
        a = torch.rand(8, 16, device=fg.device, dtype=torch.bfloat16) + 0.5
        b = torch.rand(16, device=a.device, dtype=a.dtype) + 1.5
        g = torch.randn_like(a)
        ac, bc = (v.cpu().double().requires_grad_() for v in (a, b))
        _, gold = torch.autograd.grad(torch.div(ac, bc), (ac, bc), g.cpu().double())
        _, got = fg.div_backward(g, a, b)
        low_a, low_b = (v.clone().requires_grad_() for v in (a, b))
        _, native = torch.autograd.grad(low_a / low_b, (low_a, low_b), g)
        target = gold.to(a.dtype)
        bad.append(
            (int((got.cpu() != target).sum()), int((native.cpu() != target).sum()))
        )
    print("BF16 divide, mismatches vs rounded double (FlagGems, torch)", bad)


def division_launcher(fg):
    """Reusing the frozen generic plan can bake in a previous unit stride."""
    from importlib import import_module
    import torch

    m = import_module("flag_gems.ops.true_divide_")
    a = torch.ones(67, 73, device=fg.device)
    b = torch.arange(1.0, a.numel() + 1.0, device=fg.device).view(73, 67).t()

    def run(y):
        z = a.clone()
        m._launch_generic(z, y, z.numel(), z.shape, z.stride(), y.shape, y.stride())
        ref = a.cpu().double() / y.cpu().double()
        return float((z.cpu().double() - ref).abs().max())

    m._LAUNCH_STATE.clear()
    first = run(b)
    reused = run(b[:1])
    m._LAUNCH_STATE.clear()
    cold = run(b[:1])
    print(
        "division error with transposed, reused broadcast, cold broadcast",
        first,
        reused,
        cold,
    )
    assert max(first, cold) < 1.0e-6
    if hasattr(m, "generic_vjp"):
        assert reused < 1.0e-6


def embedding_renorm_threshold(fg):
    """One nonzero entry has exactly its own p-norm for each positive order."""
    import torch

    a = torch.zeros((3, 73), device=fg.device)
    a[:, 0] = a.new_tensor([2.0, 2.25, 1.5])
    ids = torch.arange(3, device=a.device)
    y = fg.embedding_renorm_(a.clone(), ids, 2.0, 3.5)
    dw = fg.embedding_renorm_backward(torch.ones_like(a), a, ids, 2.0, 3.5)
    point = a.cpu().double().requires_grad_()
    n = torch.linalg.vector_norm(point, 3.5, dim=1)
    ref = point * torch.where(n > 2.0, 2.0 / (n + 1.0e-7), 1.0)[:, None]
    (gold,) = torch.autograd.grad(ref, point, torch.ones_like(ref))
    print(
        "embedding limit",
        float(y[0, 0]),
        float(dw[0, 0]),
        "FP64",
        float(ref.detach()[0, 0]),
        float(gold[0, 0]),
    )


def renorm_rounding(fg):
    """The upstream cancellation example in same dtype, double and FP32 opmath."""
    from importlib import import_module
    import torch

    m = import_module("flag_gems.ops.renorm")
    if hasattr(m, "row_norms_vjp"):
        fn = m.renorm_backward
    else:
        from compat import explicit_tuples

        fn = explicit_tuples(m.renorm_backward, "renorm_backward_kernel")

    def evaluate(a, g, p):
        x = a.detach().requires_grad_()
        y = torch.renorm(x, p, 1, 1.0)
        return torch.autograd.grad(y, x, g)[0]

    a = torch.full((2, 1), 0.75, device=fg.device, dtype=torch.bfloat16)
    g = torch.full_like(a, 1.0078125)
    print(
        "renorm BF16 collinear",
        float(fn(g, a, 1.0, 1, 1.0)[0, 0]),
        "torch",
        float(evaluate(a, g, 1.0)[0, 0]),
        "FP64",
        float(evaluate(a.cpu().double(), g.cpu().double(), 1.0)[0, 0]),
    )
    torch.manual_seed(417)
    for p in (1.0, 2.0, 3.0):
        a = torch.randn(2, 4096, device=fg.device, dtype=torch.bfloat16)
        g = torch.randn_like(a)
        gold = evaluate(a.cpu().double(), g.cpu().double(), p)
        calc = fn(g, a, p, 1, 1.0)
        actual = evaluate(a, g, p)
        print(
            "order",
            p,
            "relative L2 vs FP64 (FlagGems, torch)",
            [
                float((v.cpu().double() - gold).norm() / gold.norm())
                for v in (calc, actual)
            ],
        )


def negative_bytes():
    import torch
    from flag_gems.ops.negative import negative

    x = torch.tensor([0, 1, 2, 127, 128, 199, 255], dtype=torch.uint8, device="cuda")
    actual = negative(x)
    print("FlagGems", actual.tolist(), "ATen", x.neg().tolist())
    torch.testing.assert_close(actual, x.neg())


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "flaggems-ref" / "src"))
    cache = Path(os.environ.get("FLAGGEMS_CACHE_DIR", Path.home() / ".flaggems"))
    os.environ["FLAGGEMS_CACHE_DIR"] = str(cache / "vtc-bench" / "ref")
    import flag_gems

    for dim in (1, 2):
        exact_nearest(flag_gems, dim)
    pool_ceil()
    sinc_cancellation(flag_gems)
    im2col_coverage()
    margin_at_zero(flag_gems)
    product_rounding()
    std_mean_quantization()
    padded_group()
    eval_instance()
    tiny_instance()
    centered_batch_statistics()
    dot_cancellation()
    strided_base_mask()
    condensed_tail(flag_gems)
    nearest3d_window(flag_gems)
    arcsinh_cancellation(flag_gems)
    ldexp_complex_exponent(flag_gems)
    fmod_multiples(flag_gems)
    division_launcher(flag_gems)
    division_broadcast(flag_gems)
    embedding_renorm_threshold(flag_gems)
    renorm_rounding(flag_gems)
