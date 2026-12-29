"""Check a dense transpose and the flat stores in the digamma bridge."""

import argparse
from pathlib import Path
import sys

import torch


def check(arm):
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / ("flaggems-" + arm) / "src"))
    import flag_gems

    x = torch.arange(1.0, 13.0, device="cuda").reshape(3, 4).t()
    ref = torch.digamma(x.cpu().double())
    for point in (x.contiguous(), x):
        y = flag_gems.digamma(point)
        diff = (y.cpu() - ref).abs().max().item()
        print(arm, point.stride(), y.stride(), diff)
        if point.is_contiguous() or arm == "vtc":
            torch.testing.assert_close(y.cpu(), ref.float(), rtol=3e-6, atol=2e-6)
        else:
            torch.testing.assert_close(
                y.cpu().t().flatten(), ref.float().flatten(), rtol=3e-6, atol=2e-6
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("ref", "vtc"))
    check(parser.parse_args().arm)
