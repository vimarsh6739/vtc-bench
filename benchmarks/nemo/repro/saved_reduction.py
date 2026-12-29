"""A disjoint saved scalar loss and a nested reduction over a read-only input."""

import torch
import triton
import triton.language as tl
import vtc


@triton.jit
def total(X, Lengths, Out, cols, BLOCKS: tl.constexpr):
    n = tl.minimum(tl.load(Lengths), 16)
    result = 0.0
    for i in range(n):
        row_sum = 0.0
        for j in range(BLOCKS):
            c = 16 * j + tl.arange(0, 16)
            x = tl.load(X + i * cols + c, mask=c < cols, other=float("-inf"))
            row_sum += tl.sum(tl.exp(x), 0)
        result += tl.log(row_sum)
    tl.store(Out, result)


def main():
    torch.manual_seed(42)
    n = torch.tensor([7], device="cuda", dtype=torch.int32)
    for cols in (13, 29):
        x = torch.randn((7, cols), device="cuda", requires_grad=True)
        y = torch.empty(1, device="cuda")
        dy = torch.ones_like(y)
        dx = torch.zeros_like(x)
        tiles = triton.cdiv(cols, 16)
        print(f"blocks={tiles}")
        total[(1,)](x.detach(), n, y, cols, tiles)
        reverse = vtc.autodiff(total, fast_math=True, saved_output_args=("Out",), zeroed_grad_args=("X",))
        reverse[(1,)](vtc.Duplicated(x.detach(), dx), vtc.Const(n), vtc.Duplicated(y, dy), cols, tiles)
        ref = x.logsumexp(-1).sum()
        ref.backward()
        torch.testing.assert_close(y[0], ref)
        torch.testing.assert_close(dx, x.grad)


if __name__ == "__main__":
    main()
