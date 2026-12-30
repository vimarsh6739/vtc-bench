"""Check normalized Based and ReBased pullbacks against FP64 and time CUDA graphs."""

import argparse
import csv
import multiprocessing
import os
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor
from importlib import import_module
from pathlib import Path

from cases import ROOT


def passed(errors):
    return all(0 <= error < 0.005 for error in errors)


def reference(op, inputs, seed):
    import torch

    leaves = [x.detach().double().requires_grad_() for x in inputs]
    q, k, v = [x.transpose(1, 2) for x in leaves]
    scores = (q @ k.transpose(-1, -2)) * q.shape[-1] ** -0.5
    if op == "based":
        weights, eps = 1 + scores + 0.5 * scores.square(), 1e-6
    else:
        weights, eps = scores.square(), 1e-5
    weights = weights.tril()
    probs = weights / (weights.sum(-1, keepdim=True) + eps)
    y = (probs @ v).transpose(1, 2)
    return y.detach(), *torch.autograd.grad(y, leaves, seed.double())


def measure(checkout, op, tokens, first, seeds, check_only, *, report=False):
    os.environ.update(FLA_CACHE_MODE="disabled", FLA_DISABLE_BACKEND_DISPATCH="1")
    sys.path.insert(0, str(ROOT / checkout))
    import fla
    import torch

    if Path(fla.__file__).resolve().parent != ROOT / checkout / "fla":
        raise RuntimeError(f"Expected {checkout}, imported {fla.__file__}")
    forward = getattr(import_module(f"fla.ops.{op}.parallel"), f"parallel_{op}")
    errors = []

    def prepare(index):
        torch.manual_seed(index)
        xs = [torch.randn(2, tokens, 8, 32, dtype=torch.float16, device="cuda", requires_grad=True)
              for _ in range(3)]
        dy = torch.randn_like(xs[0])
        saved = [t.detach().clone() for t in (*xs, dy)]
        expected = reference(op, xs, dy)
        y = forward(*xs)

        def backward():
            return torch.autograd.grad(y, xs, dy, retain_graph=True)

        def check(grads):
            for x, before in zip((*xs, dy), saved, strict=True):
                torch.testing.assert_close(x, before, rtol=0, atol=0)
            values = [float((x.detach().double() - ref).norm() / ref.norm())
                      for x, ref in zip((y, *grads), expected, strict=True)]
            if not check_only and not passed(values):
                raise ValueError(f"{checkout} {op} seed {index} relative L2 errors {values}")
            return values

        return backward, check, saved

    with torch.cuda.stream(torch.cuda.Stream()):
        for i in range(first, first + seeds):
            step, check, _ = prepare(i)
            errors.append(check(step()))
        if check_only:
            return [[checkout, op, tokens, i, *row] for i, row in enumerate(errors, first)]
        step, check, saved = prepare(first)
        for _ in range(3):
            step()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            grads = step()
        for _ in range(3):
            graph.replay()
            check(grads)
        pairs = []
        for i in range(64):
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            for _ in range(2):
                graph.replay()
            start.record()
            for _ in range(12):
                graph.replay()
            end.record()
            if i >= 7:
                pairs.append((start, end))
        torch.cuda.synchronize()
        times = [a.elapsed_time(b) * 1000 / 12 for a, b in pairs]
        check(grads)
    if report:
        from loss_backward import fingerprint

        return {
            "runs_us": times,
            "signature": {
                "inputs": fingerprint(saved),
                "device": str(torch.cuda.get_device_properties(0).uuid),
                "op": op, "tokens": tokens, "first_seed": first, "seeds": seeds,
            },
            "errors": dict(zip(("out", "dq", "dk", "dv"), map(max, zip(*errors, strict=True)), strict=True)),
        }
    quartiles = statistics.quantiles(times, n=4, method="inclusive")
    return [checkout, op, tokens, first, seeds, *quartiles, *map(max, zip(*errors, strict=True))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--op", choices=("based", "rebased"), required=True)
    parser.add_argument("--tokens", type=int, default=1024)
    parser.add_argument("--seeds", type=int, default=12)
    parser.add_argument("--first-seed", type=int, default=100)
    parser.add_argument("--check-only", action="store_true", help="Report every seed before failing on errors")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.seeds < 1 or args.tokens < 1:
        parser.error("--seeds and --tokens must be positive")

    kind = "checks" if args.check_only else "backward"
    output = args.output or ROOT / f"results/{args.op}_{kind}.csv"
    rows = []
    for checkout in ("fla-ref", "fla-vtc"):
        with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as pool:
            result = pool.submit(measure, checkout, args.op, args.tokens, args.first_seed,
                                 args.seeds, args.check_only).result()
        if args.check_only:
            failures = [r[3] for r in result if not passed(r[4:])]
            print(f"{checkout} {args.op} failed {len(failures)}/{args.seeds} seeds {failures}", flush=True)
            rows.extend(result)
        else:
            print(f"{checkout} {args.op} median {result[6]:.2f} us, "
                  f"IQR {result[5]:.2f}–{result[7]:.2f} us", flush=True)
            rows.append(result)

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as f:
        writer = csv.writer(f)
        if args.check_only:
            writer.writerow(["checkout", "op", "tokens", "seed", "rel_o", "rel_dq", "rel_dk", "rel_dv"])
        else:
            writer.writerow(["checkout", "op", "tokens", "first_seed", "seeds", "p25_us", "median_us", "p75_us",
                             "max_rel_o", "max_rel_dq", "max_rel_dk", "max_rel_dv"])
        writer.writerows(rows)
    if args.check_only and any(not passed(row[4:]) for row in rows):
        raise SystemExit(f"Relative L2 check failed. See {output}")


if __name__ == "__main__":
    main()
