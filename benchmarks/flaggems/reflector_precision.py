"""Compare a tiled reflector with a CPU FP64 matrix product."""

import sys
from pathlib import Path
import argparse
import torch


def check(fg, arm, left):
    torch.manual_seed(42)
    packed, tau = torch.geqrf(torch.randn(2, 135, 1, dtype=torch.float64))
    x = torch.randn(2, 135, 9, dtype=torch.float64)
    if not left:
        x = x.transpose(-1, -2)
    pts = [t.requires_grad_() for t in (packed, tau, x)]
    v = torch.cat((torch.ones_like(tau), packed[:, 1:, 0]), 1)
    h = (
        torch.eye(135, dtype=x.dtype)[None, :, :]
        - tau[:, :, None] * v[:, :, None] * v[:, None, :]
    )
    y = h @ x if left else x @ h
    seed = torch.randn_like(y)
    grads = torch.autograd.grad(y, pts, seed)
    inputs = [t.detach().cuda().requires_grad_() for t in pts]
    got = fg.ormqr(*inputs, left=left)
    dev = torch.autograd.grad(got, inputs, seed.cuda())
    errors = [
        float((r.detach().cpu() - e.detach()).norm() / e.detach().norm())
        for r, e in zip((got, *dev), (y, *grads))
    ]
    print("left" if left else "right", arm, "relative L2 (y, da, dt, dx)", errors)
    if arm == "ref":
        assert errors[0] > 1e-9
    else:
        assert errors[0] < 1e-11
    assert max(errors[1:]) < 1e-11


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("ref", "vtc"))
    arm = parser.parse_args().arm
    sys.path.insert(
        0, str(Path(__file__).resolve().parents[2] / ("flaggems-" + arm) / "src")
    )
    import flag_gems

    for left in (True, False):
        check(flag_gems, arm, left)
