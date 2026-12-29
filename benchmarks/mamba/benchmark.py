"""Paired Mamba reverse-mode comparisons on one CUDA device."""

import argparse
import json
import multiprocessing
import os
import subprocess
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from statistics import median
from unittest.mock import patch

if __package__:
    from .cases import CONFIGS, make_case
    from .inventory import audit
else:
    from cases import CONFIGS, make_case
    from inventory import audit

ROOT = Path(__file__).resolve().parents[2]
FP32_ONLY = {"segsum", "segsum-varlen"}
DTYPES = {"fp32": "float32", "fp16": "float16", "bf16": "bfloat16"}


def dispatch(kernels, expected, generated):
    names = [k["name"] for k in kernels if k["phase"] == "backward"]
    if generated:
        if len(names) != 1 or not names[0].startswith("revdiffe"):
            raise RuntimeError(f"Expected one generated pullback, observed {names}")
    elif tuple(names) != expected:
        raise RuntimeError(f"Expected handwritten {expected}, observed {names}")
    return names


def as_tuple(value):
    return value if isinstance(value, tuple) else (value,)


def time_step(step, expected, dtype, targets, replay):
    """Profile fully warmed backward or training work, including initialization."""
    import torch
    from liger.measurement import check, profile

    if replay == "graph":
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            captured = step()
        run = graph.replay
    else:
        run = step
    for _ in range(5):
        run()
    names = [e.name for e in profile(run, 1)]
    if [name for name in names if name in targets] != targets:
        raise RuntimeError(f"Cannot identify {targets} in CUDA trace {names}")
    samples = {"gpu_step": [], "backward_triton": []}
    for _ in range(3):
        events = profile(run, 29)
        if [e.name for e in events] != names * 29:
            raise RuntimeError("GPU launch sequence changed during measurement")
        batch = {scope: [] for scope in samples}
        for i in range(6, 23):
            group = events[i * len(names) : (i + 1) * len(names)]
            batch["gpu_step"].append(sum(e.time_range.elapsed_us() for e in group))
            batch["backward_triton"].append(
                sum(e.time_range.elapsed_us() for e in group if e.name in targets)
            )
        for scope, values in batch.items():
            samples[scope].append(median(values))
    final = run()
    check(captured if replay == "graph" else final, expected, dtype)
    return samples, names


def evaluate(case, flags, dtype, generated, check_only):
    import torch
    from liger.measurement import check, describe, fingerprint
    from triton.compiler.compiler import CompiledKernel

    active = case.active or tuple(case.inputs)
    host = {k: (v.double() if v.is_floating_point() else v) for k, v in case.inputs.items()}
    work = {k: v.cuda() for k, v in case.inputs.items()}
    leaves = [host[k].requires_grad_() for k in active]
    if case.backward is None:
        for k in active:
            work[k].requires_grad_()

    phase = "forward"

    def forward():
        nonlocal phase
        phase = "forward"
        value = case.forward(**work)
        if case.backward is None:
            return as_tuple(value), ()
        ys, saved = value
        return as_tuple(ys), saved

    def result(ys, grads):
        return {
            **{f"out{i}": y.detach() for i, y in enumerate(ys)},
            **{"d" + k: g.detach() for k, g in zip(active, as_tuple(grads), strict=True)},
        }

    untouched = fingerprint(work.values())
    ys, saved = forward()
    if fingerprint(work.values()) != untouched:
        raise AssertionError("Forward changed an input")
    rng = torch.Generator().manual_seed(flags["seed"] + 1)
    seeds = tuple(torch.randn(y.shape, generator=rng).to(y.dtype).cuda() for y in ys)
    original = [*work.values(), *seeds, *ys, *(x for x in saved if x is not None)]
    frozen = fingerprint(original)
    refs = as_tuple(case.oracle(**host))
    target = refs if case.consumer is None else case.consumer(*refs)
    grads = torch.autograd.grad(target, leaves, tuple(g.cpu().double() for g in seeds))
    expected = result(refs, grads)

    def backward(outputs, state, cotangents):
        nonlocal phase
        phase = "backward"
        if case.backward is None:
            grads = torch.autograd.grad(outputs, [work[k] for k in active], cotangents, retain_graph=True)
        else:
            grads = case.backward(work, outputs, state, cotangents)
        return result(outputs, grads)

    def step():
        outputs, state = forward() if flags["phase"] == "training" else (ys, saved)
        return backward(outputs, state, seeds)

    # Include a cold call, an exact zero seed and the original seed again.
    # No restore between calls. Backward must leave incoming tensors intact.
    check(backward(ys, saved, seeds), expected, dtype)
    zero = backward(ys, saved, tuple(torch.zeros_like(g) for g in seeds))
    for k in active:
        if zero["d" + k].count_nonzero():
            raise AssertionError(f"Nonzero d{k} with zero seed")
    if fingerprint(original) != frozen:
        raise AssertionError("Backward changed inputs, seeds or saved outputs")

    launches = []
    observe_original = CompiledKernel.launch_metadata

    def observe(kernel, grid, stream, *args):
        launches.append((kernel, grid, args, phase))
        return observe_original(kernel, grid, stream, *args)

    with patch.object(CompiledKernel, "launch_metadata", observe):
        actual = step()
    errors = check(actual, expected, dtype)
    kernels = [describe(*launch) for launch in launches]
    targets = dispatch(kernels, case.handwritten, generated)
    row = {
        "errors": errors,
        "kernels": kernels,
        "zero_seed_checked": True,
        "inputs": fingerprint([*work.values(), *seeds]),
        "shapes": {k: [list(v.shape), str(v.dtype), list(v.stride())] for k, v in work.items()},
        "outputs": {k: [list(v.shape), str(v.dtype)] for k, v in actual.items()},
    }
    if not check_only:
        row["runs_us"], row["events"] = time_step(step, expected, dtype, targets, flags["replay"])
    if fingerprint(original) != frozen:
        raise AssertionError("Measured step changed inputs, seeds or saved outputs")
    return row


def run(arm, op, config, args):
    checkout = ROOT / f"mamba-{arm}"
    if not (checkout / ".git").exists():
        raise RuntimeError("Initialize both mamba-ref and mamba-vtc")
    if str(checkout) not in sys.path:
        sys.path[:0] = [str(checkout), str(ROOT / "benchmarks")]
    os.environ["TRITON_F32_DEFAULT"] = "ieee"
    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    import mamba_ssm
    import torch

    if Path(mamba_ssm.__file__).resolve().parents[1] != checkout:
        raise RuntimeError(f"Wrong Mamba checkout: {mamba_ssm.__file__}")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.manual_seed(args.seed)
    dtype = getattr(torch, DTYPES[args.dtype])
    flags = {
        "op": op,
        "config": config,
        "seed": args.seed,
        "dtype": args.dtype,
        "phase": args.phase,
        # Packed segment indexing reads CUDA offsets on the host.
        "replay": "eager" if op == "segsum-varlen" else "graph",
    }
    with torch.cuda.stream(torch.cuda.Stream()):
        case = make_case(op, config, dtype, arm == "vtc")
        flags["seeds"] = (
            "outputs" if case.consumer is None else "exp(prefix), exp(suffix), transpose(exp(segments))"
        )
        row = evaluate(case, flags, dtype, arm == "vtc", args.check_only)
    info = torch.cuda.get_device_properties(torch.cuda.current_device())
    environment = dict(
        device=str(info.uuid),
        hardware=info.name,
        cuda=torch.version.cuda,
        torch=str(torch.__version__),
        python=sys.version.split()[0],
        **{k: version(k) for k in ("triton", "vtc", "enzyme-ad", "einops")},
        env={
            k: os.environ.get(k)
            for k in (
                "TRITON_F32_DEFAULT",
                "NVIDIA_TF32_OVERRIDE",
                "TRITON_PTXAS_PATH",
                "MAMBA_DETERMINISTIC",
                "TRITON_CACHE_AUTOTUNING",
            )
        },
    )
    row.update(
        arm=arm,
        flags=flags,
        environment=environment,
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip(),
    )
    return row


def pair(ref, vtc):
    for key in ("inputs", "shapes", "outputs", "flags", "environment"):
        if ref[key] != vtc[key]:
            raise ValueError(f"Mismatch across checkouts in {key}")
    if ref.get("runs_us", {}).keys() != vtc.get("runs_us", {}).keys():
        raise ValueError("Different timing scopes")
    ratios = {
        key: median(vtc["runs_us"][key]) / median(values) for key, values in ref.get("runs_us", {}).items()
    }
    return {"ref": ref, "vtc": vtc, "vtc_over_ref": ratios}


def compare(selected, args):
    results = {f"{op}/{cfg}": {} for op, cfg in selected}
    failures = []
    for arm in ("ref", "vtc"):
        with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as pool:
            for op, config in selected:
                key = f"{op}/{config}"
                row = results[key]
                try:
                    item = pool.submit(run, arm, op, config, args).result()
                    row[arm] = item
                    worst = max(v["l2"] for v in item["errors"].values())
                    print(f"{key:30} {arm} passed FP64, max relative L2 {worst:.3g}", flush=True)
                    if arm == "vtc" and "ref" in row:
                        results[key] = pair(row["ref"], item)
                        for scope, ratio in results[key]["vtc_over_ref"].items():
                            print(f"  {args.phase} {scope} VTC / handwritten {ratio:.3f}x", flush=True)
                except Exception as exc:  # noqa: BLE001 - record either arm and fail the run below
                    traceback.print_exc()
                    row["error_" + arm] = str(exc)
                    failures.append(f"{key}/{arm}")
    report = {"protocol": 1, "utc": datetime.now(UTC).isoformat(), "results": results}
    path = args.report
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temp.replace(path)
    print(f"Saved {path}")
    if failures:
        raise SystemExit("Failures: " + ", ".join(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    select = parser.add_mutually_exclusive_group()
    select.add_argument("--list", action="store_true")
    select.add_argument("--coverage", action="store_true")
    select.add_argument("--op", choices=["all", *CONFIGS], default="swiglu")
    parser.add_argument("--config", help="named configuration, or all")
    parser.add_argument("--dtype", choices=DTYPES, default="fp32")
    parser.add_argument("--phase", choices=["backward", "training"], default="backward")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--report", type=Path, default=ROOT / "results/mamba.json")
    args = parser.parse_args()
    if args.list:
        for op, configs in CONFIGS.items():
            suffix = " [fp32 only]" if op in FP32_ONLY else ""
            print(f"{op:22} {', '.join(configs)}{suffix}")
        return
    if args.coverage:
        print(audit())
        return
    selected = []
    for op in CONFIGS if args.op == "all" else (args.op,):
        if op in FP32_ONLY and args.dtype != "fp32":
            reason = f"{op} requires FP32 decay inputs in the handwritten exponential pullback"
            if args.op != "all":
                parser.error(reason)
            print(f"Skipping {op} for {args.dtype}. {reason}.")
            continue
        options = CONFIGS[op]
        if args.config not in (None, "all", *options):
            parser.error(f"Unknown configuration {args.config} for {op}")
        selected.extend((op, c) for c in (options if args.config == "all" else (args.config or options[0],)))
    compare(selected, args)


if __name__ == "__main__":
    main()
