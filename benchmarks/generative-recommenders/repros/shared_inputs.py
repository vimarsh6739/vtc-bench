"""Check shared primal and cotangent storage through the public training APIs."""

from pathlib import Path
import sys

import torch
from torch.nn import functional as F

here = Path(__file__).resolve()
sys.path[:0] = [str(here.parents[1]), str(here.parents[3] / "generative-recommenders-vtc")]
from measurement import compare
from generative_recommenders.ops.triton import (
    triton_addmm as mm,
    triton_hstu_linear as hstu,
    triton_jagged as jagged,
    triton_jagged_reverse as reverse,
    triton_jagged_tensors as tensors,
    triton_layer_norm as norm,
    triton_swiglu as swiglu,
)


def check(label, forward, reference, x):
    saved = x.detach().clone()
    cpu = saved.cpu().double().requires_grad_()
    y, ref = forward(x), reference(cpu)
    (ys, refs) = ((y,), (ref,)) if isinstance(y, torch.Tensor) else (y, ref)
    if len(ys) == 1:
        seeds = (x.detach() if y.shape == x.shape else torch.cat([x.detach(), x.detach()]),)
    else:
        seeds = x.detach().split([t.shape[0] for t in ys])
    (grad,) = torch.autograd.grad(refs, cpu, tuple(d.double().cpu() for d in seeds))
    for factor in (1, 0, -1, 1):
        incoming = seeds if factor == 1 else tuple(d * factor for d in seeds)
        original = [d.clone() for d in incoming]
        (g,) = torch.autograd.grad(ys, x, incoming, retain_graph=True)
        keys = [f"y{i}" for i in range(len(ys))] + ["d_input"]
        compare(
            dict(zip(keys, (*ys, g), strict=True)),
            dict(zip(keys, (*refs, grad * factor), strict=True)),
            False,
        )
        torch.testing.assert_close(x, saved, rtol=0, atol=0)
        torch.testing.assert_close(list(incoming), original, rtol=0, atol=0)
    print("PASS", label, flush=True)


if __name__ == "__main__":
    torch.manual_seed(19)
    torch.backends.cuda.matmul.allow_tf32 = False
    x = (torch.randn(33, 33, device="cuda") * 0.125).requires_grad_()
    off = torch.tensor([0, 13, 33], device="cuda")
    a = torch.tensor([0, 4, 17], device="cuda")
    b = off - a

    def layer(v):
        return F.layer_norm(v, (33,), v[0], v[0], 1e-5)

    tests = [
        (
            "reverse",
            lambda v: reverse.triton_jagged_reverse(v, off),
            lambda v: torch.cat([v[:13].flip(0), v[13:].flip(0)]),
        ),
        (
            "broadcast",
            lambda v: jagged.triton_jagged_dense_broadcast_add(20, off, v, v[:2]),
            lambda v: torch.cat([v[:13] + v[0], v[13:] + v[1]]),
        ),
        (
            "concat",
            lambda v: jagged.triton_concat_2D_jagged(40, v, v, off, off),
            lambda v: torch.cat([v[:13], v[:13], v[13:], v[13:]]),
        ),
        (
            "split",
            lambda v: tensors.triton_split_2D_jagged(20, v, 17, 16, None, None, a, b),
            lambda v: (torch.cat([v[:4], v[13:26]]), torch.cat([v[4:13], v[26:]])),
        ),
        ("matrix", lambda v: mm.triton_addmm(v, v, v), lambda v: v @ v + v),
        ("norm", lambda v: norm.triton_layer_norm(v, v[0], v[0], 1e-5), layer),
        (
            "swish",
            lambda v: norm.triton_traceable_swish_layer_norm(v, [33], v[0], v[0], 1e-5),
            lambda v: v * torch.sigmoid(layer(v)),
        ),
        (
            "gate",
            lambda v: hstu.triton_norm_mul_dropout(v, v, v[0], v[0], 1e-5, 0.0, False),
            lambda v: v * layer(v),
        ),
        ("swiglu", lambda v: swiglu.triton_swiglu_fwd(v, v, v), lambda v: F.silu(v @ v.T) * (v @ v.T)),
    ]
    for name, forward, reference in tests:
        check(name, forward, reference, x)
