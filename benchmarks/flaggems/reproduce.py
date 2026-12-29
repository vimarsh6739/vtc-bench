"""Fixed launches to distinguish VTC limitations from FlagGems integration errors."""

import argparse

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice
import vtc


@triton.jit
def external(x, y, FN: tl.constexpr):
    offsets = tl.arange(0, 128)
    value = tl.load(x + offsets)
    if FN == "erf":
        result = libdevice.erf(value)
    elif FN == "exp":
        result = libdevice.exp(value)
    elif FN == "pow":
        result = libdevice.pow(value, 2.0)
    else:
        result = tl.exp(value)
    tl.store(y + offsets, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fn", choices=("erf", "exp", "pow", "control"))
    fn = parser.parse_args().fn
    torch.manual_seed(42)
    x = torch.randn(128, device="cuda")
    y, dx = torch.empty_like(x), torch.zeros_like(x)
    seed = torch.randn_like(y)
    ref = x.cpu().double().requires_grad_()
    expected = {"pow": torch.square, "erf": torch.erf}.get(fn, torch.exp)(ref)
    (grad,) = torch.autograd.grad(expected, ref, seed.cpu().double())
    external[(1,)](x, y, fn, num_warps=4)
    torch.testing.assert_close(y.cpu().double(), expected, rtol=2e-6, atol=1e-7)
    reverse = vtc.autodiff(external, fast_math=True, zeroed_grad_args=("x",))
    reverse[(1,)](
        vtc.Duplicated(x, dx), vtc.DuplicatedNoNeed.from_seed(seed), fn, num_warps=4
    )
    torch.testing.assert_close(dx.cpu().double(), grad, rtol=2e-6, atol=1e-7)
    print(f"{fn} passes FP64")


if __name__ == "__main__":
    main()
