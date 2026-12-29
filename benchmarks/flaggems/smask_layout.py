"""Isolate coordinate order for a two-axis COO payload."""

import argparse
from importlib import import_module
from pathlib import Path
import sys
import torch


def check(arm):
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / ("flaggems-" + arm) / "src"))
    m = import_module("flag_gems.ops.sparse_mask")
    x = (
        torch.arange(2 * 3 * 2 * 3, device="cuda", dtype=torch.float32)
        .reshape(2, 3, 2, 3)
        .requires_grad_()
    )
    indices = torch.tensor([[0, 1], [1, 2]], device="cuda")
    y = m._SparseMaskGather.apply(x, indices, x.shape, 2, 2, (2, 3))
    r = x.cpu().detach().double().requires_grad_()
    values = r[tuple(indices.cpu())]
    seed = torch.arange(12, dtype=x.dtype, device=x.device).reshape(y.shape)
    (dx,) = torch.autograd.grad(y, x, seed)
    (want,) = torch.autograd.grad(values, r, seed.cpu().double())
    print(arm, "first payload", y[0].tolist(), "expected", values[0].tolist())
    print("VJP peak absolute error", (dx.cpu() - want).abs().max().item())
    if arm == "vtc":
        assert torch.equal(y.cpu(), values)
        assert torch.equal(dx.cpu(), want)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=["ref", "vtc"])
    check(parser.parse_args().arm)
