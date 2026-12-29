"""Reproduce reverse tape lowering for GPU-resident lengths and nested exits."""

import argparse

import torch
import triton
import triton.language as tl
import vtc


@triton.jit
def recurrence(X, Lengths, Loss, BOUND: tl.constexpr, TWO_EXITS: tl.constexpr):
    n = tl.load(Lengths)
    if n < 0:
        tl.store(Loss, float("nan"))
        return
    if TWO_EXITS:  # noqa: SIM102 - specialize the number of early exits at compile time
        if n == 0:
            tl.store(Loss, float("inf"))
            return
    if BOUND:
        n = tl.minimum(n, 8)
    value = tl.full([32], 1.0, tl.float32)
    for i in range(n):
        x = tl.load(X + 32 * i + tl.arange(0, 32))
        value = tl.sqrt(value + x)
    tl.store(Loss, tl.sum(value, 0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["bounded", "unbounded", "exits"])
    mode = parser.parse_args().mode
    x = torch.ones((8, 32), device="cuda", requires_grad=True)
    dx = torch.zeros_like(x)
    n = torch.tensor([5], device="cuda", dtype=torch.int32)
    reverse = vtc.autodiff(recurrence, fast_math=True, zeroed_grad_args=("X",))
    reverse[(1,)](
        vtc.Duplicated(x.detach(), dx),
        vtc.Const(n),
        vtc.DuplicatedNoNeed.from_seed(torch.ones(1, device="cuda")),
        BOUND=mode != "unbounded",
        TWO_EXITS=mode == "exits",
    )
    value = 1.0
    for row in x[:5]:
        value = torch.sqrt(value + row)
    value.sum().backward()
    torch.testing.assert_close(dx, x.grad)


if __name__ == "__main__":
    main()
