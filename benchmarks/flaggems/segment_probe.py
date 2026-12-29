"""Check the reverse of bounded ragged products and sign-dependent tie rules."""

import argparse
import torch
import triton
import triton.language as tl
import vtc


@triton.jit
def product(x, offsets, out, N: tl.constexpr, BOUNDED: tl.constexpr):
    row = tl.program_id(0)
    start = tl.load(offsets + row)
    end = tl.load(offsets + row + 1)
    n = end - start
    if BOUNDED:
        n = tl.minimum(n, N)
    acc = tl.full((), 1.0, tl.float32)
    for j in range(n):
        value = tl.load(x + start + j)
        acc = acc * value
    tl.store(out + row, acc)


def check(bounded):
    x = torch.linspace(0.0, 1.5, 13, device="cuda")
    t = torch.tensor([0, 4, 4, 13], device="cuda")
    out = x.new_empty(3)
    g = torch.tensor([1.0, -0.5, -0.25], device="cuda")
    dx = torch.zeros_like(x)
    a = x.cpu().double().requires_grad_()
    ref = torch.segment_reduce(a, "prod", offsets=t.cpu())
    (want,) = torch.autograd.grad(ref, a, g.double().cpu())
    product[(3,)](x, t, out, 13, bounded)
    torch.testing.assert_close(out.cpu(), ref.float())
    vtc.autodiff(product, fast_math=True, zeroed_grad_args=("x",))[(3,)](
        vtc.Duplicated(x, dx),
        vtc.Const(t),
        vtc.DuplicatedNoNeed.from_seed(g),
        13,
        bounded,
    )
    torch.testing.assert_close(dx.cpu(), want.float())
    print("passes FP64")


def ties():
    for kind in ("min", "max"):
        x = torch.ones(2, dtype=torch.float64, requires_grad=True)
        y = torch.segment_reduce(x, kind, lengths=torch.tensor([2]))
        pos, neg = (
            torch.autograd.grad(y, x, torch.full_like(y, g), retain_graph=True)[0]
            for g in (1.0, -1.0)
        )
        print(
            kind,
            "positive",
            pos.tolist(),
            "negative",
            neg.tolist(),
            "linear",
            torch.equal(neg, -pos),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("ties", "bounded", "unbounded"))
    mode = p.parse_args().mode
    if mode == "ties":
        ties()
    else:
        check(mode == "bounded")
