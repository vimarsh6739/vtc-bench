"""Demonstrate the VTC grid specialization tradeoff for changing NeMo lattice shapes."""

import torch
import triton
import triton.language as tl
import vtc


@triton.jit(do_not_specialize=["rows"])
def square(x, out, rows, BLOCK: tl.constexpr):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offset < rows * 8
    value = tl.load(x + offset, mask=mask, other=0.0)
    tl.store(out + offset, value * value, mask=mask)


def variants(zeroed):
    reverse = vtc.autodiff(square, fast_math=True, zeroed_grad_args=("x",) if zeroed else ())
    cache = square.device_caches[torch.cuda.current_device()][0]
    initial = len(cache)
    counts = []
    for rows in (32, 17, 64):
        x = torch.randn(rows, 8, device="cuda")
        grad = torch.zeros_like(x)
        seed = torch.randn_like(x)
        expected = 2 * x * seed
        reverse[lambda meta: (triton.cdiv(meta["rows"] * 8, meta["BLOCK"]),)](
            vtc.Duplicated(x, grad), vtc.DuplicatedNoNeed.from_seed(seed), rows, BLOCK=64
        )
        torch.testing.assert_close(grad, expected)
        counts.append(len(cache) - initial)
    return counts


if __name__ == "__main__":
    torch.manual_seed(42)
    for zeroed in (False, True):
        print(f"zeroed_grad_args enabled={zeroed}, cumulative compiled variants {variants(zeroed)}")
