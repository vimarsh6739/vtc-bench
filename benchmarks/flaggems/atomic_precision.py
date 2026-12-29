"""Isolate precision loss from many scattered contributions to a shared shadow."""

import torch
import triton
import triton.language as tl
import vtc


@triton.jit
def repeat_channels(x, y, channels, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(x + i % channels)
    tl.store(y + i, value)


def run(dtype, count):
    x = torch.ones(2, device="cuda", dtype=dtype)
    dx = torch.zeros_like(x)
    seed = torch.ones(2 * count, device=x.device, dtype=dtype)
    reverse = vtc.autodiff(repeat_channels, zeroed_grad_args=("x",), fast_math=True)
    reverse[(seed.numel() // 256,)](
        vtc.Duplicated(x, dx),
        vtc.DuplicatedNoNeed.from_seed(seed),
        x.numel(),
        BLOCK=256,
    )
    print(dtype, "expected per channel", count, "observed", dx.tolist(), flush=True)
    if dtype == torch.float64 or count <= (1 << 24):
        torch.testing.assert_close(dx, torch.full_like(x, count), atol=0, rtol=0)


if __name__ == "__main__":
    for dtype in (torch.float32, torch.float64):
        for count in (1 << 19, 1 << 25):
            run(dtype, count)
