"""Isolate a broadcast whose gradient can round before an FP32 update.

One program reduces 32 rows, another contributes the cancelling term.
The exact derivative of the first column is one in both input formats.
On dev38 the two controls produce zero. The two variants used by the
integration must give one. A future optimizer can fix the controls too.
"""

import torch
import triton
import triton.language as tl
import vtc


@triton.jit
def add_bias(X, Bias, Y, HAS_X: tl.constexpr, CAST_FIRST: tl.constexpr):
    rows = tl.program_id(0) * 32 + tl.arange(0, 32)
    cols = tl.arange(0, 32)
    idx = rows[:, None] * 32 + cols[None, :]
    b = tl.load(Bias + cols)
    acc = tl.zeros((32, 32), tl.float32)
    if HAS_X:
        acc = tl.load(X + idx).to(tl.float32)
    if CAST_FIRST:
        acc += b.to(tl.float32)[None, :]
    else:
        acc += b[None, :].to(tl.float32)
    tl.store(Y + idx, acc.to(Y.dtype.element_ty))


def check(dtype, scale):
    x = torch.ones((96, 32), dtype=dtype, device="cuda")
    b = torch.ones(32, dtype=dtype, device="cuda")
    dy = torch.zeros_like(x)
    dy[0, 0], dy[1, 0], dy[64, 0] = scale, 1, -scale
    before = dy.clone()
    vjp = vtc.autodiff(add_bias, zeroed_grad_args=("Bias",), fast_math=True)
    inp = b.double().requires_grad_()
    # X stands in for the FP32 result of a nonempty product. Without X
    # the output is just a broadcast, as in a zero-width contraction.
    for has_x, cast_first, wide_seed in (
        (True, False, False),
        (True, True, False),
        (False, True, False),
        (False, True, True),
    ):
        ref = inp.expand_as(x)
        if has_x:
            ref = ref + x.double()
        (expected,) = torch.autograd.grad(ref, inp, dy.double())
        y = torch.empty_like(x)
        add_bias[(3,)](x, b, y, has_x, cast_first)
        torch.testing.assert_close(y.double(), ref, rtol=0, atol=0)
        db = torch.zeros_like(b, dtype=torch.float32)
        seed = dy.float() if wide_seed else dy
        vjp[(3,)](
            vtc.Const(x), vtc.Duplicated(b, db), vtc.DuplicatedNoNeed.from_seed(seed), has_x, cast_first
        )
        torch.testing.assert_close(dy, before, rtol=0, atol=0)
        torch.testing.assert_close(seed, before.to(seed.dtype), rtol=0, atol=0)
        print(dtype, has_x, cast_first, wide_seed, db[0].item(), expected[0].item(), flush=True)
        # Check the two safe cases and leave the controls observable.
        if cast_first and (has_x or wide_seed):
            torch.testing.assert_close(db.double(), expected, rtol=0, atol=0)


if __name__ == "__main__":
    print("dtype has_x cast_first fp32_seed actual expected")
    check(torch.bfloat16, 256)
    check(torch.float16, 2048)
