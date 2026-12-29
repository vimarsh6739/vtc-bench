"""Check reference contracts on geometries outside paired convolution timing."""

import argparse
from pathlib import Path
import sys

import torch
import torch.nn.functional as F


def dilated3d(fg, arm):
    x = torch.randn(2, 3, 7, 6, 5, device="cuda")
    w = torch.randn(4, 3, 3, 3, 3, device="cuda")
    args = (x, w, (3, 3, 3))
    st = (1, 1, 1)
    pad = dilation = (1, 2, 3)
    result = fg.slow_conv_dilated3d(*args, None, st, pad, dilation)
    seed = torch.randn_like(result)
    dx, dw = fg.slow_conv_dilated3d_backward(seed, *args, st, pad, dilation)
    a, b = (t.cpu().double().requires_grad_() for t in (x, w))

    def oracle(d):
        y = F.conv3d(a, b, padding=d, dilation=d)
        return y, torch.autograd.grad(y, (a, b), seed.cpu().double())

    y, (u, v) = oracle(pad)
    rotated = oracle((3, 1, 2))[1][1]
    torch.testing.assert_close(result.cpu().double(), y, atol=1e-5, rtol=3e-6)
    torch.testing.assert_close(dx.cpu().double(), u, atol=1e-5, rtol=3e-6)
    print(
        "3D filter max error by geometry",
        arm,
        [(dw.cpu().double() - t).abs().max().item() for t in (v, rotated)],
    )
    torch.testing.assert_close(
        dw.cpu().double(), rotated if arm == "ref" else v, atol=1e-5, rtol=3e-6
    )


def batched(fg, arm):
    x = torch.randn(2, 2, 4, 5, device="cuda")
    w = torch.randn(3, 2, 2, 2, device="cuda")
    a, b = (t.cpu().double().requires_grad_() for t in (x, w))
    out = F.conv2d(a, b)
    g = torch.randn_like(out, dtype=torch.float32, device="cuda")
    expected = torch.autograd.grad(out, (a, b), g.cpu().double())
    try:
        grads = fg.slow_conv_dilated2d_backward(g, x, w, (2, 2), (1, 1), (0, 0), (1, 1))
    except RuntimeError as error:
        if arm != "ref" or "invalid for input of size" not in str(error):
            raise
        print("Batched 2D filter", arm, error)
        return
    for grad, want in zip(grads, expected):
        torch.testing.assert_close(grad.cpu().double(), want, atol=1e-5, rtol=3e-6)
    print("Batched 2D", arm, "passes FP64")


def batched_transpose(fg, arm):
    x = torch.randn(2, 2, 4, 5, device="cuda")
    w = torch.randn(2, 3, 2, 2, device="cuda")
    a, b = (t.cpu().double().requires_grad_() for t in (x, w))
    y = F.conv_transpose2d(a, b)
    g = torch.randn_like(y, dtype=torch.float32, device="cuda")
    u, v = torch.autograd.grad(y, (a, b), g.cpu().double())
    dx, dw = fg.slow_conv_transpose2d_backward(g, x, w, (2, 2))
    torch.testing.assert_close(dx.cpu().double(), u, atol=1e-5, rtol=3e-6)
    print(
        "Standalone transposed filter, max error for dw and N * dw",
        arm,
        [(dw.cpu().double() - t).abs().max().item() for t in (v, x.shape[0] * v)],
    )
    torch.testing.assert_close(
        dw.cpu().double(), x.shape[0] * v if arm == "ref" else v, atol=1e-5, rtol=3e-6
    )


def nnpack(fg, arm):
    # Poison empty outputs so an unwritten channel fails deterministically.
    x = torch.randn(1, 2, 4, 5, device="cuda")
    w = torch.randn(35, 2, 2, 2, device="cuda")
    b = torch.randn(35, device="cuda", requires_grad=True)
    previous = torch.are_deterministic_algorithms_enabled()
    was_fill = torch.utils.deterministic.fill_uninitialized_memory
    try:
        torch.use_deterministic_algorithms(True)
        torch.utils.deterministic.fill_uninitialized_memory = True
        out = fg.nnpack_spatial_convolution(x, w, b, (0, 0))
    finally:
        torch.use_deterministic_algorithms(previous)
        torch.utils.deterministic.fill_uninitialized_memory = was_fill
    ref = F.conv2d(x.cpu().double(), w.cpu().double(), b.cpu().double())
    print(
        "NNPACK unwritten channels and bias-only autograd",
        arm,
        torch.isnan(out).all(dim=(0, 2, 3)).sum().item(),
        out.requires_grad,
    )
    count = 32 if arm == "ref" else 35
    torch.testing.assert_close(
        out[:, :count].cpu().double(), ref[:, :count], atol=1e-5, rtol=3e-6
    )
    if arm == "ref":
        assert not out.requires_grad and torch.isnan(out[:, 32:]).all()
    else:
        g = torch.randn_like(out)
        torch.testing.assert_close(
            torch.autograd.grad(out, b, g)[0],
            torch.autograd.grad(ref, b, g.cpu().double())[0],
        )


def generic_double(fg, arm):
    x = torch.ones((1, 1, 2), device="cuda", dtype=torch.float64)
    w = x.new_ones((1, 1, 1))
    try:
        y = fg.convolution(x, w, None, [1], [0], [1], False, [0], 1)
    except Exception as error:
        if arm != "ref" or "expected accumulator dtype fp64" not in str(error):
            raise
        print("Frozen generic FP64 dot", str(error).splitlines()[-1])
        return
    torch.testing.assert_close(y, x, rtol=0, atol=0)
    print("Generic double", arm, "passes")


def channel_tile(fg, arm):
    # The reference computes a row address beyond the logical 17
    # channels. Keep those addresses inside a larger zero allocation.
    x = torch.randn(2, 17, 5, 7, device="cuda")
    backing = x.new_zeros(33, 19, 3, 3)
    w = backing[:17]
    w.normal_()
    st, pad, dl, extra = (2, 2), (1, 1), (1, 1), (0, 0)
    a = x.cpu().double().requires_grad_()
    y = F.conv_transpose2d(a, w.cpu().double(), None, st, pad, extra, 1, dl)
    g = torch.randn(y.shape, device=x.device)
    expected = torch.autograd.grad(y, a, g.cpu().double())[0]
    args = (g, x, w, st, pad, dl, True, extra, 1)
    actual = fg.convolution_overrideable_backward(*args).cpu().double()
    torch.testing.assert_close(actual[:, :16], expected[:, :16], rtol=3e-5, atol=3e-5)
    if arm == "ref":
        assert actual[:, 16].count_nonzero() == 0 and expected[:, 16].norm() > 1
        # The other frozen API uses a distinct gather, checked against
        # the very same PyTorch oracle and nontrivial cotangent.
        actual = (
            fg.convolution_backward(g, x, w, None, *args[3:], (True, False, False))[0]
            .cpu()
            .double()
        )
        print("Row 16 in the frozen overrideable gradient reads padded row 32")
    torch.testing.assert_close(actual, expected, rtol=3e-5, atol=3e-5)
    print("Channel-tile check", arm, "passes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=["ref", "vtc"])
    arm = parser.parse_args().arm
    sys.path.insert(
        0, str(Path(__file__).resolve().parents[2] / ("flaggems-" + arm) / "src")
    )
    import flag_gems

    torch.manual_seed(42)
    dilated3d(flag_gems, arm)
    batched(flag_gems, arm)
    batched_transpose(flag_gems, arm)
    nnpack(flag_gems, arm)
    generic_double(flag_gems, arm)
    channel_tile(flag_gems, arm)
