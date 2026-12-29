"""One standalone VTC reproducer per process, with no Liger dependency.

Use 'python benchmarks/liger/probes.py --help' for the list of kernels.
Each probe expects a correct VJP. A compiler diagnostic, incorrect result
or nonfinite gradient exits nonzero. See integration.md for the baseline.
"""

import argparse

import torch
import triton
import triton.language as tl
import vtc
from triton.language.extra.libdevice import rsqrt
from triton.tools.tensor_descriptor import TensorDescriptor


@triton.jit
def descriptor(x, y):
    a = x.load([0, 0])
    y.store([0, 0], a * a)


@triton.jit
def device_descriptor(x, y):
    a = tl.make_tensor_descriptor(x, [16, 16], [16, 1], [16, 16])
    b = tl.make_tensor_descriptor(y, [16, 16], [16, 1], [16, 16])
    descriptor(a, b)


@triton.jit
def device_rsqrt(x, y):
    i = tl.arange(0, 256)
    a = tl.load(x + i)
    tl.store(y + i, rsqrt(a))


@triton.jit
def native_rsqrt(x, y):
    i = tl.arange(0, 256)
    a = tl.load(x + i)
    tl.store(y + i, tl.rsqrt(a))


@triton.jit
def sigmoid(x, y):
    i = tl.arange(0, 256)
    a = tl.load(x + i)
    tl.store(y + i, a * tl.sigmoid(a))


@triton.jit
def stable(x, y):
    i = tl.arange(0, 256)
    a = tl.load(x + i)
    z = tl.exp(tl.where(a >= 0.0, -a, a))
    tl.store(y + i, a * (tl.where(a >= 0.0, 1.0, z) / (z + 1.0)))


@triton.jit
def dynamic(x, y, n):
    i = tl.arange(0, 64)
    v = tl.full((64,), 1.0, tl.float32)
    for j in range(n):
        a = tl.load(x + 64 * j + i)
        v = tl.exp(-a * v)
    tl.store(y + i, v)


@triton.jit
def conditional(x, y, n: tl.constexpr):
    i = tl.arange(0, 64)
    v = tl.full((64,), 1.0, tl.float32)
    if tl.load(x) > 0.0:
        for j in range(n):
            a = tl.load(x + 64 * j + i)
            v = tl.exp(-a * v)
    tl.store(y + i, v)


@triton.jit
def bounded(x, y, n: tl.constexpr):
    i = tl.arange(0, 64)
    v = tl.full((64,), 1.0, tl.float32)
    for j in range(n):
        a = tl.load(x + 64 * j + i)
        v = tl.exp(-a * v)
    tl.store(y + i, v)


@triton.jit
def guarded_load(x, y, n: tl.constexpr):
    i = tl.arange(0, 64)
    v = tl.full((64,), 0.0, tl.float32)
    take = tl.load(x) > 0.0
    for j in range(n):
        if take:
            a = tl.load(x + 64 * j + i)
            v += a * a
    tl.store(y + i, v)


@triton.jit
def masked_load(x, y, n: tl.constexpr):
    i = tl.arange(0, 64)
    v = tl.full((64,), 0.0, tl.float32)
    take = tl.load(x) > 0.0
    for j in range(n):
        a = tl.load(x + 64 * j + i, mask=take, other=0.0)
        if take:
            v += a * a
    tl.store(y + i, v)


def main():
    probes = (
        descriptor, device_descriptor, device_rsqrt, native_rsqrt, sigmoid, stable,
        dynamic, bounded, conditional, guarded_load, masked_load,
    )
    kernels = {k.__name__: k for k in probes}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe", choices=kernels)
    parser.add_argument(
        "--check-replay", action="store_true",
        help="Require zero global scratch and check both arms of a guarded or masked loop",
    )
    args = parser.parse_args()
    kernel = kernels[args.probe]
    if args.check_replay and kernel not in (guarded_load, masked_load):
        parser.error("--check-replay requires guarded_load or masked_load")
    with_loop = kernel in (dynamic, bounded, conditional, guarded_load, masked_load)
    x = torch.linspace(0.125, 1.0, 256, device="cuda").reshape(16, 16)
    if kernel in (sigmoid, stable):
        x = x * 300 - 160
    dx = torch.zeros_like(x)
    y = torch.empty_like(x[:4] if with_loop else x)
    dy = torch.ones_like(y)

    def wrap(a):
        return TensorDescriptor.from_tensor(a, [16, 16]) if kernel is descriptor else a

    vjp = vtc.autodiff(kernel, fast_math=True, zeroed_grad_args=("x",))
    launch = vjp[(1,)](
        vtc.Duplicated(wrap(x), wrap(dx)),
        vtc.Duplicated(wrap(y), wrap(dy)),
        *((4,) if with_loop else ()),
    )
    z = x.cpu().double().requires_grad_()
    if kernel in (descriptor, device_descriptor):
        expected = z.square()
    elif kernel in (sigmoid, stable):
        expected = z * z.sigmoid()
    elif kernel in (device_rsqrt, native_rsqrt):
        expected = z.rsqrt()
    elif kernel in (guarded_load, masked_load):
        expected = z.square().reshape(4, 4, 16).sum(0)
        print(f"global scratch per program {launch.metadata.global_scratch_size} bytes")
    else:
        expected = torch.ones_like(z[:4])
        for block in z.chunk(4):
            expected = torch.exp(-block * expected)
    (grad,) = torch.autograd.grad(expected.sum(), z)
    for key, got, ref in (("y", y, expected), ("dx", dx, grad)):
        sample = got.cpu().double()
        print(
            f"{key} max error {(sample - ref).abs().max().item():.4g}, nonfinite {(~sample.isfinite()).sum().item()}"
        )
        torch.testing.assert_close(sample, ref, atol=2e-5, rtol=1e-5)

    if args.check_replay:
        if launch.metadata.global_scratch_size:
            raise AssertionError("The guarded loop still saves tiles in global scratch")
        # The same specialization must skip the read when the guard is
        # false. Any use of the other entries would propagate NaNs.
        x.fill_(float("nan"))
        x[0, 0] = -1
        dx.zero_()
        y.fill_(float("nan"))
        dy.fill_(1.0)
        vjp[(1,)](vtc.Duplicated(x, dx), vtc.Duplicated(y, dy), 4)
        torch.testing.assert_close(y, torch.zeros_like(y))
        torch.testing.assert_close(dx, torch.zeros_like(dx))
        print("inactive branch passed")


if __name__ == "__main__":
    main()
