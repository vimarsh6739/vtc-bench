"""Compute whole-tensor relative errors without holding all FP64 values at once."""

import torch


def deviations(actual, truth):
    diff = actual.detach().double() - truth.detach()
    ref = truth.detach()
    return torch.stack((diff.norm(), ref.norm(), diff.abs().max(), ref.abs().max()))


def check(label, dtype, parts):
    norms = torch.stack(parts)
    a, b = norms[:, :2].norm(dim=0)
    c, d = norms[:, 2:].amax(dim=0)
    rel, peak = float(a / b.clamp_min(1e-30)), float(c / d.clamp_min(1e-30))
    print(label, "relative L2", rel, "relative Linf", peak, flush=True)
    from measurement import LIMITS

    l2, linf = LIMITS[dtype]
    return rel <= l2 and peak <= linf
