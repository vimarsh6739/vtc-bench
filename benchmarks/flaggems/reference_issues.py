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
