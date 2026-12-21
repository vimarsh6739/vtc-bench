"""Out-of-place SwiGLU reference for the dense Liger benchmark.

Use the same chain rule and launch geometry as Liger-Kernel cc29eda8.
The pinned backward stores into saved activations. This implementation
gives each gradient its own destination, including when a and b alias.
"""

import torch
import triton
import triton.language as tl
from liger_kernel.ops import swiglu


@triton.jit
def swiglu_pullback(dy, a, b, da, db, stride, scale, width,
                    BLOCK: tl.constexpr, ROW_WIDTH: tl.constexpr):
    base = tl.program_id(0).to(tl.int64) * stride
    col = tl.arange(0, BLOCK)
    if ROW_WIDTH is None:
        col = tl.program_id(1) * BLOCK + col
        valid = col < width
    else:
        valid = col < ROW_WIDTH

    upstream = tl.load(dy + base + col, valid, other=0)
    gate = scale.to(tl.float32)
    x = tl.load(a + base + col, valid, other=0).to(tl.float32) * gate
    y = tl.load(b + base + col, valid, other=0)
    sigmoid = tl.sigmoid(x)
    activation = x * sigmoid
    slope = activation * (1 - sigmoid) + sigmoid
    tl.store(da + base + col, upstream * slope * y * gate, valid)
    tl.store(db + base + col, upstream * activation, valid)


def launch_backward(seed, a, b, da, db, scale):
    width = seed.shape[-1]
    rows = seed.numel() // width
    tiled = swiglu._should_tile(width)
    settings = swiglu._swiglu_tile_settings if tiled else swiglu.calculate_settings
    block, warps = settings(width)
    grid = (rows, triton.cdiv(width, block)) if tiled else (rows,)
    with swiglu.device_context(a.device):
        return swiglu_pullback[grid](seed, a, b, da, db, width, float(scale), width,
                                     block, None if tiled else width, num_warps=warps)


class HandwrittenSwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b, scale):
        a, b, out = swiglu.swiglu_forward(a.contiguous(), b.contiguous(), scale)
        ctx.save_for_backward(a, b)
        ctx.scale = scale
        return out

    @staticmethod
    def backward(ctx, seed):
        a, b = ctx.saved_tensors
        da, db = torch.empty_like(a), torch.empty_like(b)
        launch_backward(seed.contiguous(), a, b, da, db, ctx.scale)
        return da.view_as(seed), db.view_as(seed), None
