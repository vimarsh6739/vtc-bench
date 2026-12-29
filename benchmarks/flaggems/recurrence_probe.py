"""Distinguish overwriting an intermediate state from reading the sequence."""

import argparse
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice
import vtc


@triton.jit
def recurrence(x, z, w, out, last, tmp, REUSE: tl.constexpr):
    b = tl.program_id(0)
    k = tl.arange(0, 16)
    table = tl.load(w + k[:, None] * 16 + k[None, :]).to(tl.float32)
    if REUSE:
        tl.store(last + b * 16 + k, tl.load(z + b * 16 + k))
    for step in range(4):
        if REUSE:
            a = tl.load(last + b * 16 + k)
            tl.store(tmp + b * 16 + k, a)
            prev = tl.load(tmp + b * 16 + k)
        else:
            if step == 0:
                prev = tl.load(z + b * 16 + k)
            else:
                prev = tl.load(out + ((step - 1) * 4 + b) * 16 + k)
        off = (step * 4 + b) * 16 + k
        v = tl.load(x + off).to(tl.float32)
        h = libdevice.tanh(v + tl.sum(table * prev[None, :].to(tl.float32), axis=1))
        tl.store(out + off, h)
        if REUSE:
            tl.store(last + b * 16 + k, h)
        elif step == 3:
            tl.store(last + b * 16 + k, h)


def run(reuse, low, partial, warps):
    torch.manual_seed(42)
    dtype = torch.float16 if low else torch.float32
    x, z, w = [
        (torch.randn(*s, device="cuda") * 0.05).to(dtype)
        for s in [(4, 4, 16), (4, 16), (16, 16)]
    ]
    g = torch.randn_like(x)
    gh = torch.randn_like(z)
    a, h, u = leaves = [t.cpu().double().requires_grad_() for t in (x, z, w)]
    states = []
    for row in a:
        h = torch.tanh(row + h @ u.t())
        states.append(h)
    ref = torch.stack(states)
    grads = torch.autograd.grad((ref, h), leaves, (g.cpu().double(), gh.cpu().double()))
    dx, dz, dw = [torch.zeros_like(t) for t in (x, z, w)]
    active = ("z", "w") if partial else ("x", "z", "w")
    reverse = vtc.autodiff(recurrence, fast_math=True, zeroed_grad_args=active)
    if reuse:
        outputs = (
            vtc.DuplicatedNoNeed.from_seed(g),
            vtc.Duplicated(torch.empty_like(gh), gh.clone()),
            vtc.Duplicated(torch.empty_like(z), torch.zeros_like(z)),
        )
    else:
        outputs = (
            vtc.Duplicated(torch.empty_like(g), g.clone()),
            vtc.DuplicatedNoNeed.from_seed(gh),
            None,
        )
    reverse[(4,)](
        vtc.Const(x) if partial else vtc.Duplicated(x, dx),
        vtc.Duplicated(z, dz),
        vtc.Duplicated(w, dw),
        *outputs,
        reuse,
        num_warps=warps,
        num_stages=1,
    )
    errors = [
        float((d.cpu().double() - e).norm() / e.norm())
        for d, e in zip([dz, dw], grads[1:])
    ]
    print("state, weight relative L2", errors)
    if warps == 1:
        assert max(errors) < (0.002 if low else 3.0e-6)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("reuse", "low", "partial"):
        p.add_argument("--" + name, action="store_true")
    p.add_argument("--warps", type=int, choices=(1, 4), default=4)
    run(**vars(p.parse_args()))
