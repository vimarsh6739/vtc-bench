"""A one-ULP change before truncation can select a different fmod quotient."""

import argparse
import torch
import triton
import triton.language as tl
import vtc


@triton.jit
def remainder(a, b, y, EXACT: tl.constexpr):
    i = tl.arange(0, 16)
    x = tl.load(a + i)
    divisor = tl.load(b + i)
    if EXACT:
        v = tl.div_rn(x, divisor)
    else:
        v = x / divisor
    q = tl.where(v < 0.0, tl.ceil(v), tl.floor(v))
    tl.store(y + i, x - q * divisor)


def run(exact):
    a = torch.tensor([1.671875, 0.578125] * 8, device="cuda")
    b = torch.tensor([0.8359375, -0.578125] * 8, device="cuda")
    y = torch.empty_like(a)
    g = torch.linspace(-1.0, 1.0, 16, device="cuda")
    da, db = torch.zeros_like(a), torch.zeros_like(b)
    ar, br = (v.cpu().double().requires_grad_() for v in (a, b))
    ref = torch.fmod(ar, br)
    want = torch.autograd.grad(ref, (ar, br), g.cpu().double())
    remainder[(1,)](a, b, y, exact)
    reverse = vtc.autodiff(remainder, fast_math=True, zeroed_grad_args=("a", "b"))
    reverse[(1,)](
        vtc.Duplicated(a, da),
        vtc.Duplicated(b, db),
        vtc.DuplicatedNoNeed.from_seed(g),
        exact,
    )
    print(
        "first values",
        y[:2].tolist(),
        "divisor gradients",
        db[:2].tolist(),
        "expected",
        want[1][:2].tolist(),
    )
    for got, gold in zip((db, da, y), (*reversed(want), ref)):
        torch.testing.assert_close(got.cpu(), gold.float(), atol=0.0, rtol=0.0)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("exact", "normal"))
    run(p.parse_args().mode == "exact")
