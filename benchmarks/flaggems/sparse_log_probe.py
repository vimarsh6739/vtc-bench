"""Exercise short butterflies and the upstream sparse payload join."""

import argparse
from importlib import import_module
from pathlib import Path
import sys
import traceback

import torch


def check(arm):
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / ("flaggems-" + arm) / "src"))
    m = import_module("flag_gems.ops._sparse_log_softmax")
    torch.manual_seed(42)
    ids = torch.arange(4, device="cuda")[None]
    for dense, axis in [((3, 513), 2), ((65, 3), 1)]:
        values = torch.randn(4, *dense, device="cuda")
        x = torch.sparse_coo_tensor(
            ids, values, values.shape, is_coalesced=True
        ).requires_grad_()
        try:
            y = m._sparse_log_softmax(x, axis, False)
        except Exception:
            if (
                arm == "vtc"
                or "reshape() cannot change total number" not in traceback.format_exc()
            ):
                raise
            print(arm, dense, "invalid reshape in the 128-lane butterfly")
            continue
        g = torch.randn_like(values)
        seed = torch.sparse_coo_tensor(ids, g, values.shape, is_coalesced=True)
        (got,) = torch.autograd.grad(y, x, seed)
        r = values.cpu().double().requires_grad_()
        expected = r.log_softmax(axis)
        (want,) = torch.autograd.grad(expected, r, g.cpu().double())
        torch.testing.assert_close(
            y.values().cpu().double(), expected, rtol=3e-6, atol=1e-6
        )
        err = (got.values().cpu().double() - want).abs()
        print(arm, dense, "maximum VJP error", err.max().item())
        if arm == "vtc":
            torch.testing.assert_close(
                got.values().cpu().double(), want, rtol=3e-6, atol=3e-6
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=["ref", "vtc"])
    check(parser.parse_args().arm)
