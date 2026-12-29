"""Check that every trailing payload column is written in sparse softmax."""

import argparse
from importlib import import_module
from pathlib import Path
import sys

import torch


def run(arm):
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / ("flaggems-" + arm) / "src"))
    m = import_module("flag_gems.ops._sparse_softmax")
    torch.manual_seed(42)
    values = torch.randn(3, 5, 131, device="cuda")
    ids = torch.arange(3, device="cuda")[None]
    cfg = m._plan(values.shape, 1, 1, (5, 131), 3, ids, values.dtype, True)
    out = torch.full_like(values, float("nan"))
    m._case_b_forward(cfg, values, out)
    expected = values.cpu().double().softmax(1)
    missing = torch.where(out.isnan().any(dim=(0, 1)))[0].tolist()
    print(arm, "unwritten columns", missing)
    if arm == "vtc":
        torch.testing.assert_close(out.cpu().double(), expected, rtol=3e-6, atol=1e-6)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=["ref", "vtc"])
    run(parser.parse_args().arm)
