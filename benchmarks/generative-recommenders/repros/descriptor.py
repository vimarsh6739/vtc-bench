"""Isolate reverse support for the tensor descriptors used by persistent GEMM."""

import argparse

import torch
import triton
import triton.language as tl
import vtc
from triton.tools.tensor_descriptor import TensorDescriptor


@triton.jit
def copy_tile(src, dst):
    tile = src.load([0, 0])
    dst.store([0, 0], tile)


@triton.jit
def device_copy(src, dst):
    a = tl.make_tensor_descriptor(src, [32, 32], [32, 1], [32, 32])
    b = tl.make_tensor_descriptor(dst, [32, 32], [32, 1], [32, 32])
    tile = a.load([0, 0])
    b.store([0, 0], tile)


def descriptor(tensor):
    return TensorDescriptor(tensor, tensor.shape, tensor.stride(), [32, 32])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", action="store_true")
    parser.add_argument("--omit", action="store_true")
    args = parser.parse_args()
    if args.device:
        triton.set_allocator(lambda size, align, stream: torch.empty(size, device="cuda", dtype=torch.uint8))
        kernel = device_copy
        wrap = lambda x: x
    else:
        kernel, wrap = copy_tile, descriptor
    torch.manual_seed(42)
    x = torch.randn((32, 32), dtype=torch.float16, device="cuda")
    y, dx, dy = torch.empty_like(x), torch.zeros_like(x), torch.randn_like(x)
    kernel[(1,)](wrap(x), wrap(y))
    torch.testing.assert_close(y, x, atol=0, rtol=0)
    print("Descriptor primal passed", flush=True)
    vjp = vtc.autodiff(kernel, fast_math=True, zeroed_grad_args=("src",))
    vjp[(1,)](
        vtc.Duplicated(wrap(x), wrap(dx)),
        vtc.DuplicatedNoNeed.from_seed(dy) if args.omit else vtc.Duplicated(wrap(y), wrap(dy.clone())),
    )
    torch.testing.assert_close(dx, dy, atol=0, rtol=0)
    print("Descriptor reverse passed")
