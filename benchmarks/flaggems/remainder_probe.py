"""Check the rounded-quotient and subnormal cases on each checkout."""

import argparse
from pathlib import Path
import sys

import torch


def check(arm):
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / ("flaggems-" + arm) / "src"))
    import flag_gems

    x = torch.tensor([0.7, -0.7, 1e-45, -1e-45, 1e-45, -1e-45, 1e30, -1e30, -2.0, 2.0])
    y = torch.tensor([0.1, -0.1, 2.0, 2.0, -2.0, -2.0, 2.0, 2.0, 2.0, -2.0])
    ref = torch.remainder(x.double(), y.double()).float()
    value = flag_gems.remainder(x.cuda(), y.cuda()).cpu()
    print(arm, "dividend, divisor, FP64 rounded, actual")
    print(torch.stack([x, y, ref, value], dim=1))
    if arm == "vtc":
        assert torch.equal(value, ref)
        assert torch.equal(value.signbit(), ref.signbit())
    _, d = flag_gems.remainder_backward(torch.ones_like(x).cuda(), x.cuda(), y.cuda())
    print("divisor gradient at the two rounded quotients", d[:2])
    torch.testing.assert_close(d[:2].cpu(), -torch.floor_divide(x, y)[:2])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("ref", "vtc"))
    check(parser.parse_args().arm)
