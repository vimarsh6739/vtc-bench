"""Compare saved_output_args and saved_value for a loop with advancing pointers."""

import argparse

import torch
import triton
import triton.language as tl
import vtc


@triton.jit
def contraction(X, Y, W, Out, Saved, length, REUSE: tl.constexpr):
    i = tl.arange(0, 32)
    h = tl.arange(0, 16)
    acc = tl.zeros((32, 32), tl.float32)
    xptr = X + i[:, None] + h[None, :] * 32
    yptr = Y + i[None, :] + h[:, None] * 32
    wptr = W + h
    last = tl.load(W + length - 1)
    for k in range(0, 64, 16):
        step = k + h
        x = tl.load(xptr, step[None, :] < length, 0.0)
        y = tl.load(yptr, step[:, None] < length, 0.0)
        w = tl.load(wptr, step < length, 0.0)
        w = tl.exp(tl.minimum(last - w, 0.0))
        xptr += 16 * 32
        yptr += 16 * 32
        wptr += 16
        acc += tl.dot(x, y * w[:, None], input_precision="ieee")
    off = i[:, None] * 32 + i[None, :]
    if REUSE:
        acc = vtc.saved_value(acc, tl.load(Saved + off))
    else:
        tl.store(Saved + off, acc)
    tl.store(Out + off, acc * acc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotated", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(431)
    values = [torch.randn(39, 32, device="cuda") * 0.2 for _ in range(2)]
    values.append(torch.randn(39, device="cuda"))
    grads = [torch.zeros_like(v) for v in values]
    seed = torch.randn(32, 32, device="cuda")
    saved = torch.empty_like(seed)
    contraction[(1,)](*values, torch.empty_like(seed), saved, 39, False)
    original = saved.clone()
    vtc.autodiff(
        contraction,
        fast_math=True,
        zeroed_grad_args=("X", "Y", "W"),
        saved_output_args=() if args.annotated else ("Saved",),
    )[(1,)](
        *(vtc.Duplicated(v, d) for v, d in zip(values, grads, strict=True)),
        vtc.DuplicatedNoNeed.from_seed(seed),
        vtc.Const(saved),
        39,
        args.annotated,
    )
    x, y, w = [v.double().requires_grad_() for v in values]
    expected = torch.autograd.grad(
        (x.T @ (y * torch.exp((w[-1] - w).clamp(max=0))[:, None])).square(), (x, y, w), seed.double()
    )
    for got, want in zip(grads, expected, strict=True):
        torch.testing.assert_close(got.double(), want, atol=4e-5, rtol=1e-5)
    assert torch.equal(saved, original)
