"""Check reverse support for floating atomic extrema and a CAS product."""

import argparse

import torch
import triton
import triton.language as tl
import vtc


@triton.jit
def update(x, out, MODE: tl.constexpr, BLOCK: tl.constexpr):
    lane = tl.arange(0, BLOCK)
    value = tl.load(x + lane)
    if MODE == "prod":
        address = (out + lane).to(tl.pointer_type(tl.int32), bitcast=True)
        done = tl.full((BLOCK,), 0, tl.int1)
        finished = False
        while not finished:
            bits = tl.load(address)
            previous = bits.to(tl.float32, bitcast=True)
            new = tl.where(done, previous, previous * value)
            returned = tl.atomic_cas(
                address, bits, new.to(tl.int32, bitcast=True), sem="acq_rel"
            )
            done |= returned == bits
            finished = tl.sum(done.to(tl.int32)) == BLOCK
    elif MODE == "amax":
        tl.atomic_max(out + lane, value, sem="relaxed")
    else:
        tl.atomic_min(out + lane, value, sem="relaxed")


def run(mode):
    torch.manual_seed(42)
    x = torch.randn(128, device="cuda")
    base = torch.randn_like(x)
    y = base.clone()
    update[(1,)](x, y, mode, x.numel())
    op = {"amax": torch.maximum, "amin": torch.minimum, "prod": torch.mul}[mode]
    a, b = [t.cpu().double().requires_grad_() for t in (x, base)]
    ref = op(a, b)
    torch.testing.assert_close(y.cpu(), ref.float())
    seed = torch.randn_like(y)
    dx, db = torch.zeros_like(x), seed.clone()
    reverse = vtc.autodiff(update, fast_math=True, zeroed_grad_args=("x",))
    reverse[(1,)](
        vtc.Duplicated(x, dx), vtc.Duplicated(base.clone(), db), mode, x.numel()
    )
    for actual, want in zip(
        (dx, db), torch.autograd.grad(ref, (a, b), seed.cpu().double())
    ):
        torch.testing.assert_close(actual.cpu(), want.float(), rtol=3e-6, atol=1e-7)
    print(mode, "matched FP64")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("amax", "amin", "prod"))
    run(parser.parse_args().mode)
