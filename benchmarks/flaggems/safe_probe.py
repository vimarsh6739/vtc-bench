"""Check coverage of wide rows in two original safe softmax entries."""

from importlib import import_module
from pathlib import Path
import sys

import torch


def main():
    src = Path(__file__).resolve().parents[2] / "flaggems-ref" / "src"
    sys.path.insert(0, str(src))
    generic = import_module("flag_gems.ops._safe_softmax")
    turing = import_module("flag_gems.runtime.backend._nvidia.turing.ops._safe_softmax")
    x = torch.zeros(1, 4097, device="cuda")
    y = torch.full_like(x, -123.0)
    generic._safe_softmax_kernel[(1,)](x, y, 1, 4097, BLOCK_SIZE=4096)
    print("generic last element", y[0, -1].item(), "expected", 1 / 4097)
    x[0, :4096] = -torch.inf
    y = turing._safe_softmax(x, -1)
    print("Turing last probability", y[0, -1].item(), "expected", 1.0)
    print("Turing NaNs", int(y.isnan().sum()))


if __name__ == "__main__":
    main()
