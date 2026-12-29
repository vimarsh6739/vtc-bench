"""Library-independent reproductions for reductions, scans and packed loads."""

import argparse
import torch
import triton
import triton.language as tl
import vtc


@triton.jit
def mul(a, b):
    return a * b


@triton.jit
def kernel(x, y, length, CASE: tl.constexpr):
    i = tl.arange(0, 32)
    a = tl.load(x + i)
    if CASE == "scan":
        tl.store(y + i, tl.cumsum(a, axis=0))
    elif CASE == "product_scan":
        tl.store(y + i, tl.associative_scan(a, 0, mul))
    elif CASE == "split" or CASE == "gather":
        pairs = tl.reshape(a, (16, 2))
        if CASE == "split":
            left, right = tl.split(pairs)
        else:
            left = tl.reshape(
                tl.gather(pairs, tl.full((16, 1), 0, tl.int32), axis=1), (16,)
            )
            right = tl.reshape(
                tl.gather(pairs, tl.full((16, 1), 1, tl.int32), axis=1), (16,)
            )
        tl.store(y + tl.arange(0, 16), left * right)
    elif CASE == "max_runtime" or CASE == "max_static":
        acc = tl.full((32,), -float("inf"), tl.float32)
        n = 64 if CASE == "max_static" else length
        for start in range(0, n, 32):
            acc = tl.maximum(acc, tl.load(x + i + start))
        tl.store(y, tl.max(acc, 0))
    elif CASE == "abs_zero":
        tl.store(y, tl.max(tl.abs(a), 0))
    elif CASE == "abs_guard":
        tl.store(y, tl.max(tl.where(a == 0, 0.0, tl.abs(a)), 0))
    elif CASE == "nested_ties":
        tl.store(y, tl.max(tl.max(tl.reshape(a, (4, 8)), 1), 0))
    elif CASE == "flat_ties":
        tl.store(y, tl.max(a, 0))
    else:
        tl.store(y, tl.reduce(a, 0, mul))


def check(case):
    torch.manual_seed(42)
    n = 64 if case.startswith("max_") else 32
    x = torch.randn(n, device="cuda") * 0.125 + 1
    if case in ("product_zero", "product_scan"):
        x[5] = 0
    if case == "product_zeros":
        x[5] = 0
        x[11] = 0
    if case.endswith("ties"):
        x[[0, 1, 31]] = 2
    if case.startswith("abs_"):
        x.zero_()
    a = x.cpu().double().requires_grad_()
    if case in ("split", "gather"):
        want = a.reshape(16, 2).prod(-1)
    elif case == "scan":
        want = a.cumsum(0)
    elif case == "product_scan":
        want = a.cumprod(0)
    elif case.startswith("max_") or case.endswith("ties"):
        want = a.amax()
    elif case.startswith("abs_"):
        want = torch.linalg.vector_norm(a, float("inf"))
    else:
        want = a.prod()
    y = x.new_empty(want.shape)
    g = torch.randn_like(y)
    old = g.clone()
    kernel[(1,)](x, y, n, case)
    torch.testing.assert_close(y.cpu(), want.float())
    (ref,) = torch.autograd.grad(want, a, g.cpu().double())
    dx = torch.zeros_like(x)
    reverse = vtc.autodiff(kernel, fast_math=True, zeroed_grad_args=("x",))
    reverse[(1,)](vtc.Duplicated(x, dx), vtc.DuplicatedNoNeed.from_seed(g), n, case)
    assert torch.equal(g, old)
    torch.testing.assert_close(dx.cpu(), ref.float(), rtol=1e-5, atol=1e-6)
    print(case, "passed FP64")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "case",
        choices=(
            "product",
            "product_zero",
            "product_zeros",
            "scan",
            "product_scan",
            "split",
            "gather",
            "max_runtime",
            "max_static",
            "abs_zero",
            "abs_guard",
            "nested_ties",
            "flat_ties",
        ),
    )
    check(parser.parse_args().case)
