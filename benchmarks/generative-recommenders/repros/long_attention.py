"""Check the full 32K history and its VJP using a bounded-memory FP64 oracle."""

import argparse
from pathlib import Path
import sys

import torch


def reference(inputs, seed, targets, window):
    # Slice only the query dimension. Every chunk sees all keys and values.
    # PyTorch accumulates the key and value gradients across those chunks.
    q, k, v = leaves = [a[:, 0, :].detach().double().requires_grad_() for a in inputs]
    n, d = q.shape
    history = n - targets
    rows = torch.arange(n, device=q.device)
    time = rows.clamp_max(history)
    y = torch.empty_like(v)
    for start in range(0, n, 256):
        part = slice(start, start + 256)
        distance = time[part, None] - time[None, :]
        allowed = (distance > 0) | (rows[part, None] == rows[None, :])
        if window:
            allowed &= distance <= window
        score = (q[part] @ k.T) * d**-0.5
        output = (torch.nn.functional.silu(score) * allowed / n) @ v
        y[part] = output.detach()
        output.backward(seed[part, 0, :].double())
    return y, *(a.grad for a in leaves)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tma", action="store_true")
    parser.add_argument("--window", type=int, default=0)
    args = parser.parse_args()
    path = Path(__file__).resolve().parents[3] / "generative-recommenders-vtc"
    sys.path.insert(0, str(path))
    from generative_recommenders.ops.triton.triton_hstu_attention import triton_hstu_mha

    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    # Match the upstream long-sequence test's maximum history, target
    # count, head width and dtype. Use one sequence and one head.
    history, targets, d = 32768, 32, 128
    n = history + targets
    inputs = [
        torch.empty((n, 1, d), dtype=torch.bfloat16, device="cuda").uniform_(-0.1, 0.1).requires_grad_()
        for _ in range(3)
    ]
    dy = torch.randn_like(inputs[-1])
    before = [t.detach().clone() for t in (*inputs, dy)]
    print("TMA", args.tma, "length", n, "window", args.window, flush=True)
    out = triton_hstu_mha(
        n,
        d**-0.5,
        *inputs,
        torch.tensor([0, n], device="cuda"),
        torch.tensor([targets], device="cuda"),
        args.window,
        enable_tma=args.tma,
    )
    grads = torch.autograd.grad(out, inputs, dy)
    for t, copy in zip((*inputs, dy), before, strict=True):
        torch.testing.assert_close(t, copy, atol=0, rtol=0)
    print("Computing FP64 reference", flush=True)
    oracle = reference(inputs, dy, targets, args.window)
    for name, result, truth in zip(("y", "dQ", "dK", "dV"), (out, *grads), oracle, strict=True):
        err = result[:, 0, :].detach().double() - truth
        l2 = float(err.norm() / truth.norm())
        linf = float(err.abs().max() / truth.abs().max())
        print(name, "relative L2", l2, "relative Linf", linf, flush=True)
        if not (l2 <= 0.008 and linf <= 0.016):
            raise AssertionError(f"{name} failed BF16 limits")
    print("peak allocated GiB", torch.cuda.max_memory_allocated() / 2**30)
