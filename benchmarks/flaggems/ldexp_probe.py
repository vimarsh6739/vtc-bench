"""Independent integer-exponent scaling probes without FlagGems."""

import argparse

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
import vtc


@triton.jit
def scale(x, e, y, bits: tl.constexpr):
    i = tl.arange(0, 8)
    a = tl.load(x + i)
    n = tl.load(e + i)
    if bits:
        # This example keeps both the source and result normalized.
        word = a.to(tl.int32, bitcast=True)
        value = (word + (n << 23)).to(tl.float32, bitcast=True)
    else:
        value = libdevice.ldexp(a, n)
    tl.store(y + i, value)


def check(mode):
    bits = mode == "bits"
    for device in (("cpu", "cuda") if mode == "oracle" else ("cuda",)):
        x = torch.linspace(
            1.0, 1.875, 8, dtype=torch.float32 if bits else torch.float64, device=device
        )
        exponent = torch.arange(-4, 4, dtype=torch.int32, device=device)
        point = x.double().requires_grad_()
        expected = point * torch.tensor(
            [2.0**i for i in range(-4, 4)], device=device, dtype=torch.float64
        )
        seed = torch.linspace(-0.75, 1.5, 8, device=device, dtype=x.dtype)
        (want,) = torch.autograd.grad(expected, point, seed.double())
        if mode == "oracle":
            native = torch.ldexp(point, exponent)
            assert torch.equal(expected, native)
            (got,) = torch.autograd.grad(native, point, seed.double())
            print(
                device,
                "integer exponent",
                got.tolist(),
                "real extension",
                want.tolist(),
            )
            continue
        dx = torch.zeros_like(x)
        y = torch.empty_like(x)
        scale[(1,)](x, exponent, y, bits)
        assert torch.equal(y, expected.to(x.dtype))
        rev = vtc.autodiff(scale, fast_math=True, zeroed_grad_args=("x",))
        rev[(1,)](
            vtc.Duplicated(x, dx),
            vtc.Const(exponent),
            vtc.DuplicatedNoNeed.from_seed(seed),
            bits,
        )
        torch.testing.assert_close(dx, want.to(dx.dtype))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("bits", "libdevice", "oracle"))
    check(parser.parse_args().mode)
