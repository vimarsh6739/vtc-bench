"""Time one backward kernel per graph on the 3072 × 12288 BF16 case."""

import argparse
import csv
import random
import sys
from statistics import median
from unittest.mock import patch

import torch
import triton
import vtc
from liger_kernel.ops import swiglu

from handwritten import launch_backward
from liger_swiglu import evaluate, generated_swiglu


def compiled_pullback(a, b, seed):
    # Let the real PyTorch binding establish the launch and ownership facts.
    # A raw vtc.autodiff launch has a different gradient accumulation contract.
    kernels = []
    cls = vtc._autodiff._AutodiffKernel
    run = cls.run

    def capture(self, *args, **kwargs):
        kernel = run(self, *args, **kwargs)
        kernels.append(kernel)
        return kernel

    with patch.object(cls, "run", capture):
        evaluate(generated_swiglu("generated"), a.requires_grad_(), b.requires_grad_(), seed, 1.)
    kernel, = kernels
    return kernel


def benchmark(random_seed, repeats):
    torch.manual_seed(random_seed)
    rows, width = 3072, 12288
    if not swiglu._should_tile(width):
        raise RuntimeError("This kernel-only benchmark requires the Liger column-tiled path")
    block, _ = swiglu._swiglu_tile_settings(width)
    grid = (rows, triton.cdiv(width, block), 1)
    x, y, dy = [torch.randn((rows, width), device="cuda").bfloat16() for _ in range(3)]
    a, b, seed = x.clone(), y.clone(), dy.clone()
    da, db, out = (torch.empty_like(a) for _ in range(3))
    generated = compiled_pullback(a.detach(), b.detach(), seed)
    handwritten = launch_backward(seed, a, b, da, db, 1.)
    torch.testing.assert_close(a, x, atol=0, rtol=0)
    torch.testing.assert_close(b, y, atol=0, rtol=0)
    torch.testing.assert_close(seed, dy, atol=0, rtol=0)
    # Both binaries use the same input, seed and gradient addresses.
    launches = {
        "generated": (generated, (a, da, b, db, out, seed, width, 1., width)),
        "handwritten": (handwritten, (seed, a, b, da, db, width, 1., width)),
    }
    u, v = x.double().requires_grad_(), y.double().requires_grad_()
    ref = torch.autograd.grad(torch.nn.functional.silu(u) * v, (u, v), dy.double())
    graphs = {}
    for name, (kernel, args) in launches.items():
        # Fail before timing if either kernel requires accumulation or mutates inputs.
        ttir = kernel.asm["ttir"]
        if "tt.atomic_rmw" in ttir or ttir.count("tt.store ") != 2:
            raise RuntimeError(f"Expected two direct gradient stores in {name}")
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            kernel[grid](*args)
        da.fill_(torch.nan)
        db.fill_(torch.nan)
        graph.replay()
        for grad, expected in zip((da, db), ref):
            torch.testing.assert_close(grad.double(), expected, atol=.1, rtol=.05)
        for value, original in zip((a, b, seed), (x, y, dy)):
            torch.testing.assert_close(value, original, atol=0, rtol=0)
        graphs[name] = graph

    order = list(graphs)
    rng = random.Random(random_seed)
    events = []
    for trial in range(-35, repeats):
        rng.shuffle(order)
        for name in order:
            a.copy_(x)
            b.copy_(y)
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            graphs[name].replay()
            end.record()
            if trial >= 0:
                events.append((name, trial, start, end))
    torch.cuda.synchronize()
    return [(name, trial, start.elapsed_time(end) * 1000) for name, trial, start, end in events]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=173)
    parser.add_argument("--repeats", type=int, default=151)
    args = parser.parse_args()
    samples = benchmark(args.seed, args.repeats)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["method", "trial", "us"])
    writer.writerows(samples)
    for method in ("generated", "handwritten"):
        us = median(t for name, _, t in samples if name == method)
        print(f"{method} median {us:.3f} µs", file=sys.stderr)
