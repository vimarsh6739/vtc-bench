"""Check cancellation in the negative tail of the normal log CDF."""

import argparse
from pathlib import Path
import sys

from mpmath import mp
import torch


def check(arm):
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / ("flaggems-" + arm) / "src"))
    import flag_gems

    def gradient(fn, dtype):
        x = torch.tensor([-40.0, -80.0], device="cuda", dtype=dtype, requires_grad=True)
        return torch.autograd.grad(fn(x).sum(), x)[0].tolist()

    mp.dps = 80
    for x in (-40, -80):
        high = mp.diff(lambda r: mp.log(mp.erfc(-r / mp.sqrt(2)) / 2), x)
        print(x, mp.nstr(high, 25))
    print("Native FP32", gradient(torch.special.log_ndtr, torch.float32))
    print("Native FP64", gradient(torch.special.log_ndtr, torch.float64))
    print(arm, gradient(flag_gems.special_log_ndtr, torch.float32))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=("ref", "vtc"))
    check(p.parse_args().arm)
