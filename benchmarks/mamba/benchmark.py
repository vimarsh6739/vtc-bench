"""Paired Mamba reverse-mode comparisons on one CUDA device."""

import argparse
import hashlib
import json
import math
import multiprocessing
import os
import shutil
import subprocess
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import ExitStack
from datetime import UTC, datetime
from functools import cache
from importlib.metadata import distribution, version
from importlib.util import find_spec
from pathlib import Path
from statistics import median
from unittest.mock import patch

if __package__:
    from .cases import CONFIGS, OPERATORS, make_case
    from .inventory import audit, audit_api, audit_fork
else:
    from cases import CONFIGS, OPERATORS, make_case
    from inventory import audit, audit_api, audit_fork

ROOT = Path(__file__).resolve().parents[2]
INLINE_PTX = {"angle-dt": "tanh.approx", "siso": "sin.approx and cos.approx"}
FIXED_DTYPES = {"segsum": "fp32", "segsum-varlen": "fp32", "siso": "bf16"}
DTYPES = {"fp32": "float32", "fp16": "float16", "bf16": "bfloat16"}


def revision(root):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root, text=True).strip()

    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}


def driver_version():
    if not shutil.which("nvidia-smi"):
        return None
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout.splitlines()[0] if result.returncode == 0 and result.stdout.strip() else None


@cache
def compiler_info(capability):
    # Use the same toolchain fingerprints as NeMo, including editable installs.
    from triton.backends.nvidia.compiler import get_ptxas, get_ptxas_version

    ptxas = Path(get_ptxas(capability).path)
    artifacts = {
        "ptxas": ptxas,
        "triton": Path(find_spec("triton").origin).parent / "_C/libtriton.so",
        "vtc": Path(find_spec("vtc").origin).parent / "_autodiff.py",
        "enzyme": distribution("enzyme-ad").locate_file("enzyme_ad/jax/enzyme_call.so"),
    }
    digests = {}
    for name, path in artifacts.items():
        if path.is_file():
            with path.open("rb") as file:
                digests[name] = hashlib.file_digest(file, "sha256").hexdigest()
    return {
        "driver": driver_version(),
        "ptxas": str(ptxas),
        "ptxas_version": get_ptxas_version(capability).strip(),
        "sha256": digests,
    }


def launch_details(description, kernel):
    meta = kernel.metadata
    src = kernel.src
    arg_names = getattr(getattr(src, "fn", None), "arg_names", ())
    description["constexprs"] = {
        arg_names[key[0]]: str(value)
        for key, value in getattr(src, "constants", {}).items()
        if isinstance(key, tuple) and len(key) == 1 and key[0] < len(arg_names)
    }
    description["cubin_sha256"] = hashlib.sha256(kernel.asm["cubin"]).hexdigest()
    # Triton scalar bounds can be infinite. Preserve them in strict JSON.
    description["scalars"] = [x if math.isfinite(x) else str(x) for x in description["scalars"]]
    description["global_scratch_bytes_per_program"] = getattr(meta, "global_scratch_size", None)
    description["num_ctas"] = getattr(meta, "num_ctas", 1)
    description["maxnreg"] = getattr(meta, "maxnreg", None)
    return description


def dispatch(kernels, expected, generated, primal, phase="backward"):
    forward = [k["name"] for k in kernels if k["phase"] == "forward"]
    wanted = [primal] if phase == "training" else []
    if forward != wanted:
        raise RuntimeError(f"Expected forward launches {wanted} in {phase}, observed {forward}")
    names = [k["name"] for k in kernels if k["phase"] == "backward"]
    if generated:
        if names != ["revdiffe" + primal]:
            raise RuntimeError(f"Expected one VJP of {primal}, observed {names}")
    elif tuple(names) != expected:
        raise RuntimeError(f"Expected handwritten {expected}, observed {names}")
    return names


def as_tuple(value):
    return value if isinstance(value, tuple) else (value,)


def saved_tensors(outputs):
    """Observe tensors saved by custom autograd functions, including views of their outputs."""
    stack = [y.grad_fn for y in outputs]
    seen = set()
    while stack:
        node = stack.pop()
        if node is None or node in seen:
            continue
        seen.add(node)
        yield from (t for t in getattr(node, "saved_tensors", ()) if t is not None)
        stack.extend(parent for parent, _ in node.next_functions)


def prepare_replay(step, replay):
    """Use the same device work for correctness checks and for timing."""
    if replay == "eager":
        return step
    import torch

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        captured = step()

    def run():
        graph.replay()
        return captured

    return run


def timing_scopes(names, targets, primal):
    """Check multiplicity before counting, including two launches of the same BMM."""
    training = ([primal] if primal else []) + targets
    if [name for name in names if name in training] != training:
        raise RuntimeError(f"Cannot identify {training} in CUDA trace {names}")
    scopes = {"gpu_step": names, "backward_triton": targets}
    if primal:
        scopes.update(forward_triton=[primal], training_triton=training)
    return {
        scope: [i for i, name in enumerate(names) if name in wanted]
        for scope, wanted in scopes.items()
    }


def time_step(run, expected, dtype, targets, primal):
    """Profile fully warmed backward or training work, including initialization."""
    from kernel_timing import profile
    from liger.measurement import check

    for _ in range(5):
        run()
    names = [e.name for e in profile(run, 1)]
    scopes = timing_scopes(names, targets, primal)
    samples = {scope: [] for scope in scopes}
    for _ in range(3):
        events = profile(run, 29)
        if [e.name for e in events] != names * 29:
            raise RuntimeError("GPU launch sequence changed during measurement")
        batch = {scope: [] for scope in samples}
        for i in range(6, 23):
            group = events[i * len(names) : (i + 1) * len(names)]
            times = [e.time_range.elapsed_us() for e in group]
            for scope, indices in scopes.items():
                batch[scope].append(sum(times[j] for j in indices))
        for scope, values in batch.items():
            samples[scope].append(median(values))
    check(run(), expected, dtype)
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
    if case.backward is None:
        original.extend(saved_tensors(ys))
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
    if fingerprint(original) != frozen:
        raise AssertionError("Cold backward changed inputs, seeds or saved outputs")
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

    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    with patch.object(CompiledKernel, "launch_metadata", observe):
        actual = step()
    extra_bytes = torch.cuda.max_memory_allocated() - baseline
    errors = check(actual, expected, dtype)
    kernels = [launch_details(describe(*launch), launch[0]) for launch in launches]
    targets = dispatch(kernels, case.handwritten, generated, flags["primal"], flags["phase"])
    row = {
        "errors": errors,
        "kernels": kernels,
        "torch_peak_extra_bytes": extra_bytes,
        "zero_seed_checked": True,
        "active_inputs": list(active),
        "inputs": fingerprint([*work.values(), *seeds]),
        "shapes": {k: [list(v.shape), str(v.dtype), list(v.stride())] for k, v in work.items()},
        "outputs": {k: [list(v.shape), str(v.dtype)] for k, v in actual.items()},
    }
    replay = prepare_replay(step, flags["replay"])
    if check_only:
        # Capture alone cannot detect missing reinitialization on graph replay.
        for _ in range(2):
            check(replay(), expected, dtype)
    else:
        primal = flags["primal"] if flags["phase"] == "training" else None
        row["runs_us"], row["events"] = time_step(replay, expected, dtype, targets, primal)
    row["replay_checked"] = True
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
    # Release unused allocations from the previous configuration, outside
    # all checks and timings. Wide SISO also needs substantial driver memory.
    torch.cuda.empty_cache()
    torch.manual_seed(args.seed)
    dtype_name = args.dtype or FIXED_DTYPES.get(op, "fp32")
    dtype = getattr(torch, DTYPES[dtype_name])
    flags = {
        "op": op,
        "primal": OPERATORS[op][0],
        "config": config,
        "large": args.large,
        "seed": args.seed,
        "dtype": dtype_name,
        "phase": args.phase,
        "tuning": "kernel-per-case" if args.tune_kernels else "library",
        # Packed segment indexing reads CUDA offsets on the host.
        "replay": "eager" if op == "segsum-varlen" else "graph",
    }
    trials = []

    def record(kernel, grid, us):
        meta = kernel.metadata
        proposal = {
            "name": kernel.name,
            "grid": list(grid),
            "warps": meta.num_warps,
            "stages": meta.num_stages,
            "registers": kernel.n_regs,
            "spills": kernel.n_spills,
            "median_us": us,
            "scalars": [],
        }
        trials.append(launch_details(proposal, kernel))

    with torch.cuda.stream(torch.cuda.Stream()), ExitStack() as stack:
        if args.tune_kernels:
            from kernel_timing import kernel_timing

            stack.enter_context(kernel_timing(record))
        case = make_case(op, config, dtype, arm == "vtc", large=args.large)
        flags["seeds"] = (
            "outputs" if case.consumer is None else "exp(prefix), exp(suffix), transpose(exp(segments))"
        )
        row = evaluate(case, flags, dtype, arm == "vtc", args.check_only)
        if args.tune_kernels:
            row["autotune_trials"] = trials
    info = torch.cuda.get_device_properties(torch.cuda.current_device())
    environment = dict(
        device=str(info.uuid),
        hardware=info.name,
        compute_capability=[info.major, info.minor],
        device_memory=info.total_memory,
        compiler=compiler_info(info.major * 10 + info.minor),
        cuda=torch.version.cuda,
        torch=str(torch.__version__),
        torch_commit=torch.version.git_version,
        python=sys.version.split()[0],
        **{k: version(k) for k in ("triton", "vtc", "enzyme-ad", "einops", "transformers")},
        env={
            k: os.environ.get(k)
            for k in (
                "TRITON_F32_DEFAULT",
                "NVIDIA_TF32_OVERRIDE",
                "TRITON_PTXAS_PATH",
                "MAMBA_DETERMINISTIC",
                "TRITON_CACHE_AUTOTUNING",
                "PYTORCH_NO_CUDA_MEMORY_CACHING",
                "PYTORCH_CUDA_ALLOC_CONF",
                "CUDA_VISIBLE_DEVICES",
                "TRITON_AUTOTUNE_BLOCK_SIZE_M",
                "TRITON_AUTOTUNE_BLOCK_SIZE_N",
                "TRITON_AUTOTUNE_BLOCK_SIZE_K",
                "TRITON_AUTOTUNE_BLOCK_SIZE_DSTATE",
            )
        },
    )
    row.update(
        arm=arm,
        flags=flags,
        environment=environment,
        **revision(checkout),
    )
    return row


def pair(ref, vtc):
    for key in ("inputs", "active_inputs", "shapes", "outputs", "flags", "environment"):
        if ref[key] != vtc[key]:
            raise ValueError(f"Mismatch across checkouts in {key}")
    if ref.get("runs_us", {}).keys() != vtc.get("runs_us", {}).keys():
        raise ValueError("Different timing scopes")
    ratios = {
        key: median(vtc["runs_us"][key]) / median(values) for key, values in ref.get("runs_us", {}).items()
    }
    return {"ref": ref, "vtc": vtc, "vtc_over_ref": ratios}


def write_report(report, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def compare(selected, args, skipped):
    report = {
        "protocol": 1,
        "utc": datetime.now(UTC).isoformat(),
        "benchmark": revision(ROOT),
        "checkouts": {arm: revision(ROOT / ("mamba-" + arm)) for arm in ("ref", "vtc")},
        "command": ["python", "run-benchmark.py", "mamba", *sys.argv[1:]],
        "check_only": args.check_only,
        "skipped": skipped,
    }
    results = {f"{op}/{cfg}": {} for op, cfg in selected}
    failures = []
    report.update(results=results, failures=failures, status="running")
    for arm in ("ref", "vtc"):
        with ExitStack() as workers:
            pool = None
            for op, config in selected:
                key = f"{op}/{config}"
                row = results[key]
                # Write before each cold compile so an interrupted run retains
                # previous pairs and identifies the operation in progress.
                report["current"] = f"{key}/{arm}"
                write_report(report, args.report)
                try:
                    if pool is None:
                        pool = workers.enter_context(
                            ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn"))
                        )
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
                    row["error_" + arm] = f"{type(exc).__name__}: {exc}"
                    failures.append(f"{key}/{arm}")
                    if isinstance(exc, BrokenProcessPool):
                        # A CUDA or compiler crash invalidates the executor.
                        # Continue later cases in a new process for this arm.
                        pool = None
    del report["current"]
    report["status"] = "failed" if failures else "complete"
    write_report(report, args.report)
    print(f"Saved {args.report}")
    if failures:
        raise SystemExit("Failures: " + ", ".join(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    select = parser.add_mutually_exclusive_group()
    select.add_argument("--list", action="store_true")
    select.add_argument("--coverage", action="store_true")
    select.add_argument("--op", choices=["all", *CONFIGS], default="swiglu")
    parser.add_argument("--large", action="store_true", help="use larger shapes for the pure Triton subset")
    parser.add_argument("--no-inline-ptx", action="store_true", help="exclude angle-dt and siso")
    parser.add_argument(
        "--tune-kernels",
        action="store_true",
        help="score Triton autotune trials on both sides by named CUDA kernel time",
    )
    parser.add_argument("--config", help="named configuration, or all")
    parser.add_argument("--dtype", choices=DTYPES, help="use FP32 by default, BF16 for SISO")
    parser.add_argument("--phase", choices=["backward", "training"], default="backward")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--report", type=Path, default=ROOT / "results/mamba.json")
    args = parser.parse_args()
    if args.list:
        for op, configs in CONFIGS.items():
            suffix = f" [{FIXED_DTYPES[op]} only]" if op in FIXED_DTYPES else ""
            print(f"{op:22} {', '.join(configs)}{suffix}")
        return
    if args.coverage:
        print(audit())
        print("Fork", audit_fork())
        print("Python signatures preserved", audit_api())
        return
    selected, skipped = [], {}
    for op in CONFIGS if args.op == "all" else (args.op,):
        if (args.no_inline_ptx or args.large) and op in INLINE_PTX:
            reason = f"Original primal uses inline PTX ({INLINE_PTX[op]})"
            if args.op != "all":
                parser.error(reason)
            skipped[op] = reason
            continue
        if op in FIXED_DTYPES and args.dtype not in (None, FIXED_DTYPES[op]):
            reason = (
                "SISO requires BF16 activations to match the handwritten BF16 state dot"
                if op == "siso"
                else f"{op} requires FP32 inputs to the handwritten exponential"
            )
            if args.op != "all":
                parser.error(reason)
            skipped[op] = reason
            print(f"Skipping {op} for {args.dtype}. {reason}.")
            continue
        options = CONFIGS[op]
        if args.config not in (None, "all", *options):
            parser.error(f"Unknown configuration {args.config} for {op}")
        selected.extend((op, c) for c in (options if args.config == "all" else (args.config or options[0],)))
    compare(selected, args, skipped)


if __name__ == "__main__":
    main()
