"""Compare FLA forward and backward together on CUDA."""

import argparse
import csv
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from importlib import import_module
from pathlib import Path

from cases import OPS, ROOT, make_inputs, shape_for


def measure(config):
    import torch
    import triton
    from torch.utils._pytree import tree_leaves

    op = getattr(import_module(config.import_path), config.func_name or config.name)
    inputs = make_inputs(config)
    if config.import_path == "fla.modules.activations":
        # Some activations expose autograd.Function.apply, which is positional.
        forward = partial(op, *inputs.values())
    else:
        forward = partial(op, **inputs, **config.extra_kwargs)
    leaves = [x for x in tree_leaves(inputs) if torch.is_tensor(x) and x.requires_grad]

    def output():
        result = forward()
        return result[0] if isinstance(result, tuple) else result

    y = output()
    torch.manual_seed(1)
    seed = torch.randn(y.shape, device=y.device, dtype=y.dtype)
    grads = torch.autograd.grad(y, leaves, seed)
    if not all(torch.isfinite(t).all() for t in (y, *grads)):
        raise ValueError(f"Non-finite output or gradient for {config.name}")
    del y, grads

    def step():
        return torch.autograd.grad(output(), leaves, seed)

    # Measure memory after autotuning and before the timer allocates its cache.
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    step()
    torch.cuda.synchronize()
    peak_mib = (torch.cuda.max_memory_allocated() - baseline) / 2**20
    ms = triton.testing.do_bench(step, return_mode="median")
    return ms, peak_mib


def run(checkout, names):
    os.environ["FLA_DISABLE_BACKEND_DISPATCH"] = "1"
    os.environ["FLA_CACHE_MODE"] = "disabled"
    sys.path.insert(0, str(ROOT / checkout))
    import fla

    if Path(fla.__file__).resolve().parent != ROOT / checkout / "fla":
        raise RuntimeError(f"Expected {checkout}, imported {fla.__file__}")
    results = {}
    for name in names:
        print(f"{checkout}  {name}", flush=True)
        results[name] = measure(OPS[name])
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--list", action="store_true", help="list training operators")
    group.add_argument("--op", choices=sorted(OPS), metavar="NAME", help="compare one operator")
    group.add_argument("--full", action="store_true", help="compare all listed operators")
    parser.add_argument("--output", type=Path, default=ROOT / "results/fla.csv")
    args = parser.parse_args()
    if args.list:
        print(*sorted(OPS), sep="\n")
        return
    names = ["l2norm", "chunk_gla"]
    if args.op:
        names = [args.op]
    elif args.full:
        names = sorted(OPS)

    # Both checkouts import as 'fla'. Release one CUDA context before starting the next.
    results = {}
    for checkout in ("fla-ref", "fla-vtc"):
        with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as worker:
            results[checkout] = worker.submit(run, checkout, names).result()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["op", "shape", "ref_ms", "vtc_ms", "speedup", "ref_peak_mib", "vtc_peak_mib"])
        print(f"{'Operator':<28} {'Ref ms':>10} {'VTC ms':>10} {'Speedup':>9} {'Ref MiB':>10} {'VTC MiB':>10}")
        for name in names:
            ref, ref_peak = results["fla-ref"][name]
            vtc, vtc_peak = results["fla-vtc"][name]
            shape = "_".join(f"{k}{v}" for k, v in shape_for(OPS[name]).items())
            writer.writerow([name, shape, ref, vtc, ref / vtc, ref_peak, vtc_peak])
            print(f"{name:<28} {ref:10.4f} {vtc:10.4f} {ref / vtc:8.2f}x {ref_peak:10.2f} {vtc_peak:10.2f}")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
