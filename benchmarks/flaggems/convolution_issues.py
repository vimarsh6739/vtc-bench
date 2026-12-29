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
