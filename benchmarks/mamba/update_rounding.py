"""Separate a BF16 decode-cache rounding discrepancy from training comparisons."""

import argparse
import sys
from pathlib import Path

import torch
from torch.nn import functional as F


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=["ref", "vtc"])
    args = parser.parse_args()
    checkout = Path(__file__).resolve().parents[2] / ("mamba-" + args.arm)
    sys.path.insert(0, str(checkout))
    from mamba_ssm.ops.triton.selective_state_update import (
        selective_state_update,
        selective_state_update_ref,
    )

    # test_selective_state_update_with_batch_indices[4096-64-True-itype2]
    torch.manual_seed(0)
    batch, width, n = 16, 4096, 64
    opts = {"device": "cuda", "dtype": torch.bfloat16}
    cache = torch.randn(10 * batch, width, n, **opts)
    ids = torch.randperm(len(cache))[:batch].to(dtype=torch.int32, device="cuda")
    x = torch.randn(batch, width, **opts)
    dt = torch.randn_like(x)
    bias = torch.rand(width, device="cuda") - 4
    a = -torch.rand(width, n, device="cuda") - 1
    b = torch.randn(batch, n, device="cuda")
    c = torch.randn(batch, n, device="cuda")
    d = torch.randn(width, device="cuda")
    z = torch.randn_like(x)
    original = cache[ids].clone()
    state = original.clone()
    params = {"D": d, "z": z, "dt_bias": bias, "dt_softplus": True}
    got = selective_state_update(cache, x, dt, a, b, c, state_batch_indices=ids, **params)
    ref = selective_state_update_ref(state, x, dt, a, b, c, **params)
    torch.testing.assert_close(cache[ids], state, rtol=0.06, atol=0.06)
    failed = ~torch.isclose(got, ref, rtol=0.06, atol=0.06)
    print(args.arm, "different at the original tolerance", int(failed.sum()), "/", got.numel())

    # The kernel produces the output from the accumulator before the BF16
    # store. PyTorch reads back the cache and also rounds the SiLU gate.
    step = F.softplus(dt.double() + bias.double()).unsqueeze(-1)
    acc = original.double() * (step * a.double()).exp()
    acc = acc + (step * b.double()[:, None]) * x.double().unsqueeze(-1)
    gate = F.silu(z.double())

    def output(values, activation):
        return ((values * c.double()[:, None]).sum(-1) + x.double() * d.double()) * activation

    exact = output(acc, gate)
    rounded_state = output(acc.bfloat16().double(), gate)
    rounded_both = output(acc.bfloat16().double(), gate.bfloat16().double())
    print("index, Triton, upstream PyTorch, FP64, rounded cache, rounded cache and gate")
    for index in failed.nonzero().tolist()[:8]:
        print(index, *(float(t[tuple(index)]) for t in (got, ref, exact, rounded_state, rounded_both)))
    for name, actual, expected in (("Triton", got, exact), ("PyTorch", ref, rounded_both)):
        err = (actual.double() - expected).abs()
        print(name, "relative L2", float(err.norm() / expected.norm()))
        # Reconstruct the affected coordinates, including the output cast.
        torch.testing.assert_close(actual[failed], expected.bfloat16()[failed], rtol=0, atol=0)


if __name__ == "__main__":
    main()
