"""Isolate the tie in fused convolution activation epilogues."""

import torch
import triton
import triton.language as tl
import vtc


@triton.jit
def rectifier(x, y, EXPLICIT: tl.constexpr, PROPAGATE: tl.constexpr):
    i = tl.arange(0, 16)
    a = tl.load(x + i)
    if PROPAGATE:
        if EXPLICIT:
            b = tl.where(a <= 0.0, 0.0, a)
        else:
            b = tl.maximum(a, 0.0, propagate_nan=tl.PropagateNan.ALL)
    else:
        if EXPLICIT:
            b = tl.where(a > 0.0, a, 0.0)
        else:
            b = tl.maximum(a, 0.0)
    tl.store(y + i, b)


def exercise(propagate, explicit):
    x = torch.tensor([-1.0, -0.0, 0.0, 1.0] * 4, device="cuda")
    out = torch.empty_like(x)
    dx = torch.zeros_like(x)
    seed = torch.arange(1.0, 17.0, device="cuda")
    point = x.cpu().double().requires_grad_()
    expected = torch.relu(point)
    grad = torch.autograd.grad(expected, point, seed.cpu().double())[0]
    rectifier[(1,)](x, out, explicit, propagate)
    torch.testing.assert_close(out.cpu(), expected.float())
    vtc.autodiff(rectifier, fast_math=True, zeroed_grad_args=("x",))[(1,)](
        vtc.Duplicated(x, dx), vtc.DuplicatedNoNeed.from_seed(seed), explicit, propagate
    )
    print(
        f"propagate={propagate}, explicit={explicit}, mismatches={(dx.cpu()!=grad).sum().item()}, dx={dx[:4].tolist()}"
    )
    if explicit:
        torch.testing.assert_close(dx.cpu(), grad.float())
    x[0] = float("nan")
    rectifier[(1,)](x, out, explicit, propagate)
    if propagate:
        assert bool(torch.isnan(out[0]))
    else:
        assert out[0].item() == 0.0


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--propagate", action="store_true")
    parser.add_argument("--explicit", action="store_true")
    args = parser.parse_args()
    exercise(args.propagate, args.explicit)
