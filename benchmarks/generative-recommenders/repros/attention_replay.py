"""Compare three loop bounds for the same ragged attention VJP without GR."""

import argparse
from unittest.mock import patch

import torch
import triton
import triton.language as tl
from triton.compiler.compiler import CompiledKernel
import vtc


@triton.jit
def _tile(Q, K, V, start, end, D: tl.constexpr):
    n = start + tl.arange(0, 16)
    p = n[:, None] * D + tl.arange(0, D)[None, :]
    k = tl.load(K + p, n[:, None] < end, 0.0)
    v = tl.load(V + p, n[:, None] < end, 0.0)
    t = tl.dot(Q, tl.trans(k), allow_tf32=False) * 0.125
    w = t / (1.0 + tl.exp(-t))
    return tl.dot(w, v, allow_tf32=False)


@triton.jit
def attention(Q, K, V, Out, Length, D: tl.constexpr, BOUND: tl.constexpr, GUARD: tl.constexpr):
    p = tl.arange(0, 16)[:, None] * D + tl.arange(0, D)[None, :]
    q = tl.load(Q + p)
    end = tl.load(Length)
    y = tl.zeros((16, D), tl.float32)
    for start in range(0, BOUND if BOUND else end, 16):
        if GUARD:
            if start < end:
                y += _tile(q, K, V, start, end, D)
        else:
            y += _tile(q, K, V, start, end, D)
    tl.store(Out + p, y)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("dynamic", "dynamic-guard", "guard", "mask"))
    mode = parser.parse_args().mode
    torch.manual_seed(42)
    n, d = 259, 64
    length = torch.tensor(n, device="cuda", dtype=torch.int32)
    q, k, v = (torch.randn(rows, d, device="cuda", requires_grad=True) for rows in (16, n, n))
    dy = torch.randn_like(q)
    y = torch.nn.functional.silu(q.double() @ k.double().T * 0.125) @ v.double()
    refs = torch.autograd.grad(y, (q, k, v), dy.double())
    dq, dk, dv = (torch.zeros_like(t) for t in (q, k, v))
    vjp = vtc.autodiff(attention, fast_math=True, zeroed_grad_args=("Q", "K", "V"))
    original = CompiledKernel.launch_metadata

    def observe(kernel, *args):
        print(kernel.name, "scratch bytes/program", kernel.metadata.global_scratch_size)
        return original(kernel, *args)

    with patch.object(CompiledKernel, "launch_metadata", observe):
        vjp[(1,)](
            vtc.Duplicated(q, dq),
            vtc.Duplicated(k, dk),
            vtc.Duplicated(v, dv),
            vtc.DuplicatedNoNeed.from_seed(dy),
            vtc.Const(length),
            D=d,
            BOUND=0 if mode.startswith("dynamic") else triton.next_power_of_2(n),
            GUARD=mode.endswith("guard"),
            num_warps=4,
            num_stages=1,
        )
    for grad, ref in zip((dq, dk, dv), refs, strict=True):
        torch.testing.assert_close(grad, ref, atol=2e-5, rtol=1e-5)
    print("PASS", mode)
