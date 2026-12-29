"""Check 130 full-length sequences against per-sequence FP64 autograd."""

import argparse
from pathlib import Path
import sys

import torch


def deviations(actual, truth):
    diff = actual.detach().double() - truth.detach()
    ref = truth.detach()
    return torch.stack((diff.norm(), ref.norm(), diff.abs().max(), ref.abs().max()))


def check(label, dtype, parts):
    norms = torch.stack(parts)
    a, b = norms[:, :2].norm(dim=0)
    c, d = norms[:, 2:].amax(dim=0)
    rel, peak = float(a / b), float(c / d)
    print(label, "relative L2", rel, "relative Linf", peak, flush=True)
    l2, linf = LIMITS[dtype]
    return rel <= l2 and peak <= linf


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=130, help="use 2 for a small verification")
    batch = parser.parse_args().batch
    path = Path(__file__).resolve()
    sys.path[:0] = [str(path.parents[1]), str(path.parents[3] / "generative-recommenders-vtc")]
    from measurement import LIMITS
    from generative_recommenders.ops.triton.triton_position import triton_add_timestamp_positional_embeddings

    torch.manual_seed(42)
    length, context, width = 32768, 10, 512
    total = batch * length
    print("elements", total * width, flush=True)
    offsets = torch.arange(batch + 1, device="cuda") * length
    sizes = torch.full((batch,), length, device="cuda", dtype=torch.long)
    targets = torch.randint(0, 11, (batch,), device="cuda")
    timestamps = torch.arange(total, device="cuda") * 97
    x = torch.empty(total, width, dtype=torch.bfloat16, device="cuda").uniform_(-0.1, 0.1).requires_grad_()
    p, t = [
        torch.empty(rows, width, device="cuda").uniform_(-1, 1).requires_grad_()
        for rows in [length + 10, 1000]
    ]
    y = triton_add_timestamp_positional_embeddings(
        x, offsets, p, t, timestamps, length + 10, context, sizes, targets, False, "log"
    )
    seed = torch.randn_like(y)
    dx, dp, dt = torch.autograd.grad(y, (x, p, t), seed)

    # Keep only one sequence worth of FP64 activations alive at a time.
    # PyTorch accumulates the shared tables in FP64 across sequences.
    pp, tt = [v.detach().double().requires_grad_() for v in (p, t)]
    rows = torch.arange(length, device="cuda")
    y_err, dx_err = [], []
    for i in range(batch):
        part = slice(i * length, (i + 1) * length)
        a = x[part].detach().double().requires_grad_()
        pos = (length - targets[i] - rows).clamp_min(0) + context
        pos = torch.where(rows < context, rows, pos.clamp_max(len(pp) - 1))
        times = timestamps[part]
        age = (times[-1] - times).double().clamp_min(1e-6) / 60.0
        bucket = age.log().long().clamp(0, len(tt) - 1)
        ref = a + pp[pos] + tt[bucket]
        ref.backward(seed[part].double())
        y_err.append(deviations(y[part], ref))
        dx_err.append(deviations(dx[part], a.grad))
    passed = [
        check("y", y.dtype, y_err),
        check("dX", dx.dtype, dx_err),
        check("dP", dp.dtype, [deviations(dp, pp.grad)]),
        check("dT", dt.dtype, [deviations(dt, tt.grad)]),
    ]
    print("peak allocated GiB", torch.cuda.max_memory_allocated() / 2**30)
    if not all(passed):
        raise SystemExit(1)
