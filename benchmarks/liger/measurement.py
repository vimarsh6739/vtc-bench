"""Validate and measure one warmed Liger step in an isolated process."""

import hashlib
import os
import shutil
from datetime import datetime, timezone
from statistics import median
from unittest.mock import patch


def fingerprint(tensors):
    import torch

    digest = hashlib.sha256()
    for x in tensors:
        digest.update(str((tuple(x.shape), x.stride(), x.dtype)).encode())
        digest.update(x.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def outputs(result):
    return result if isinstance(result, tuple) else (result,)


def check(tensors, expected, dtype):
    """Check each output and each active gradient, including zero references."""
    import torch

    rtol, peak = {
        torch.float32: (1e-5, 3e-5),
        torch.bfloat16: (0.015, 0.04),
        torch.float16: (0.003, 0.008),
    }[dtype]
    errors = {}
    if tensors.keys() != expected.keys():
        raise ValueError("Mismatch in returned outputs or gradients")
    for key, y in tensors.items():
        ref = expected[key]
        if y.shape != ref.shape or ref.dtype != torch.float64:
            raise ValueError(f"{key} has shape {y.shape}, expected {ref.shape} with an FP64 oracle")
        diff = y.detach().cpu().double() - ref
        l2 = float(diff.norm() / ref.norm().clamp_min(1e-30))
        linf = float(diff.abs().max() / ref.abs().max().clamp_min(1e-30))
        if not (l2 <= rtol and linf <= peak):
            raise AssertionError(f"{key} failed FP64 check, relative L2 {l2:.4g}, Linf {linf:.4g}")
        errors[key] = {"l2": l2, "linf": linf}
    return errors


def describe(kernel, grid, args, phase):
    from ttir_study.cross_compile import kernel_code_hash

    binary = kernel.asm["cubin"]
    code = kernel_code_hash(binary) if shutil.which("llvm-readobj") else hashlib.sha256(binary).hexdigest()
    meta = kernel.metadata
    return dict(
        phase=phase,
        name=kernel.name,
        code=code,
        grid=list(grid),
        warps=meta.num_warps,
        stages=meta.num_stages,
        shared=meta.shared,
        registers=kernel.n_regs,
        spills=kernel.n_spills,
        scalars=[a for a in args if isinstance(a, (int, float))],
    )


def profile(replay, n):
    import torch
    from torch.profiler import ProfilerActivity
    from torch.profiler import profile as capture

    torch.cuda.synchronize()
    with capture(activities=[ProfilerActivity.CUDA]) as p:
        # Kineto can drop the first few device events after profiling
        # another CUDA graph in the same process. Require a visible marker
        # before trusting the first reset or the first measured launch.
        for _ in range(32):
            torch.cuda._sleep(1)
        for _ in range(n):
            replay()
        torch.cuda.synchronize()
    events = sorted(
        (e for e in p.events() if e.device_type == torch.autograd.DeviceType.CUDA),
        key=lambda e: e.time_range.start,
    )
    return after_marker(events)


def after_marker(events):
    if not events or "spin_kernel" not in events[0].name:
        raise RuntimeError("Missing CUDA profiler start marker")
    for index, event in enumerate(events):
        if "spin_kernel" not in event.name:
            return events[index:]
    raise RuntimeError("No CUDA activity after profiler start marker")


def target_index(sig):
    # The four reference RoPE operators reuse a kernel name for forward
    # and backward. Match launches in stream order and time only the
    # occurrence belonging to the requested phase.
    if sig["target"] is None:
        return None
    phases = [k["phase"] for k in sig["kernels"] if k["name"] == sig["target"]]
    indices = [i for i, name in enumerate(sig["events"]) if name == sig["target"]]
    if len(indices) != len(phases) or phases.count(sig["phase"]) != 1:
        raise RuntimeError(f"Cannot identify {sig['target']} in {sig['phase']}")
    return indices[phases.index(sig["phase"])]


def timings(reset, step, names, target):
    """Restore primals and seeds outside each measured step, including in-place Liger paths."""

    def replay():
        reset()
        step()

    prefix = [e.name for e in profile(reset, 1)]
    pattern = prefix + names
    runs = {"gpu_step": []}
    if target is not None:
        runs["kernel"] = []
    for _ in range(3):
        for _ in range(5):
            replay()
        events = profile(replay, 59)
        if [e.name for e in events] != pattern * 59:
            raise RuntimeError("GPU launch sequence changed across replays")
        batch = {key: [] for key in runs}
        for i in range(21, 38):
            group = events[i * len(pattern) + len(prefix) : (i + 1) * len(pattern)]
            # CUDA activity time counts all device work in this training
            # call but omits host gaps, including scalar reads in loss APIs.
            batch["gpu_step"].append(sum(e.time_range.elapsed_us() for e in group))
            if target is not None:
                batch["kernel"].append(group[target].time_range.elapsed_us())
        for key in runs:
            runs[key].append(median(batch[key]))
    return runs


def evaluate(case, dtype, generated, flags, *, inspect_code):
    import torch
    import triton
    from triton.compiler.compiler import CompiledKernel

    # A CUDA copy of the original values lives outside the measured working set.
    # Several upstream backwards overwrite the saved activations or the output seed.
    names = list(case.tensors)
    indices = [names.index(k) for k in case.active]
    values = list(case.tensors.values())
    device_inputs = [x.cuda() for x in values]
    work = [x.clone().requires_grad_(i in indices) for i, x in enumerate(device_inputs)]
    active = [work[i] for i in indices]
    with torch.no_grad():
        initial = outputs(case.forward(*work))
        rng = torch.Generator().manual_seed(flags["seed"] + 1)
        seeds = [torch.randn(y.shape, dtype=torch.float32, generator=rng).to(y.dtype).cuda() for y in initial]
        del initial
    incoming = [d.clone() for d in seeds]

    def restore():
        with torch.no_grad():
            for dest, source in zip(work + incoming, device_inputs + seeds, strict=True):
                dest.copy_(source)

    def result(ys, grads):
        return {
            **{f"y{i}": y.detach() for i, y in enumerate(ys)},
            **{f"d{k}": g.detach() for k, g in zip(case.active, grads, strict=True)},
        }

    def oracle():
        args = [x.detach().double() if x.is_floating_point() else x for x in values]
        leaves = [args[i].requires_grad_() for i in indices]
        ys = outputs(case.oracle(*args))
        grads = torch.autograd.grad(ys, leaves, tuple(t.cpu().double() for t in seeds))
        return result(ys, grads)

    phase = None

    def step():
        nonlocal phase
        phase = "forward"
        ys = outputs(case.forward(*work))
        phase = "backward"
        grads = torch.autograd.grad(ys, active, incoming)
        return result(ys, grads)

    expected = oracle()
    restore()
    step()
    launches = []
    original = CompiledKernel.launch_metadata

    def observe(kernel, grid, stream, *args):
        launches.append((kernel, grid, args, phase))
        return original(kernel, grid, stream, *args)

    restore()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    with patch.object(CompiledKernel, "launch_metadata", observe):
        actual = step()
    peak = torch.cuda.max_memory_allocated() - baseline
    errors = check(actual, expected, dtype)
    types = {key: str(x.dtype) for key, x in actual.items()}
    del actual
    # Exercise the same autograd function again with zero cotangents. This
    # catches a stale accumulator even when the first call started at zero.
    restore()
    for d in incoming:
        d.zero_()
    zero = step()
    for key in case.active:
        if torch.count_nonzero(zero["d" + key]):
            raise AssertionError(f"{key} has a nonzero gradient for zero cotangents")
    del zero
    restore()
    kernels = [
        describe(kernel, grid, args, stage) if inspect_code else dict(name=kernel.name, phase=stage)
        for kernel, grid, args, stage in launches
    ]
    target = validate_dispatch(kernels, case, generated, flags["op"])
    sig = dict(
        **flags,
        inputs=fingerprint(values + seeds),
        shapes={k: list(x.shape) for k, x in case.tensors.items()},
        outputs=types,
        phase=case.phase,
        device=str(torch.cuda.get_device_properties(torch.cuda.current_device()).uuid),
        hardware=torch.cuda.get_device_name(),
        cuda=torch.version.cuda,
        protocol=3,
        tf32=os.environ.get("NVIDIA_TF32_OVERRIDE"),
        precision=os.environ.get("TRITON_F32_DEFAULT"),
        torch=str(torch.__version__),
        triton=triton.__version__,
        kernels=kernels,
        target=target,
    )
    row = dict(signature=sig, errors=errors, peak_bytes=peak, zero_seed_checked=True)
    return row, restore, step, expected


def validate_dispatch(kernels, case, generated, op):
    """Reject silent fallbacks and ambiguous single-kernel measurements."""
    reverse = [k for k in kernels if k["name"].startswith("revdiffe")]
    if len(reverse) != (case.launches if generated else 0) or any(k["phase"] != case.phase for k in reverse):
        raise RuntimeError(f"Unexpected VTC dispatch for {op}: {kernels}")
    candidates = [k for k in kernels if k["phase"] == case.phase]
    # The number of generated VJPs need not match the number of
    # handwritten kernels. A fused MLP VJP replaces two such kernels.
    if op == "mlp":
        if len(candidates) != (1 if generated else 2):
            raise RuntimeError(f"Unexpected MLP backward launches: {candidates}")
        return None
    if case.launches != 1:
        if not candidates:
            raise RuntimeError(f"Missing {case.phase} Triton launches for {op}")
        return None
    if len(candidates) != 1:
        raise RuntimeError(f"Expected a single {case.phase} Triton kernel, got {candidates}")
    return candidates[0]["name"]


def measure(row, restore, step, expected, dtype, history):
    """Capture full steps where possible, with identical boundaries for each pair."""
    import torch

    sig = row["signature"]
    reset = torch.cuda.CUDAGraph()
    with torch.cuda.graph(reset, stream=torch.cuda.current_stream()):
        restore()
    reset.replay()

    if sig["replay"] == "graph":
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            captured = step()
        run = graph.replay
    else:
        run = step

    reset.replay()
    sig["events"] = [e.name for e in profile(run, 1)]
    if not sig["events"]:
        raise RuntimeError("No GPU events in training step")
    target = target_index(sig)
    previous = next((r for r in history if r["signature"] == sig), None)
    row["reused"] = previous is not None
    if previous:
        row["runs_us"] = previous["runs_us"]
        row["timed_at"] = previous["timed_at"]
    else:
        row["runs_us"] = timings(reset.replay, run, sig["events"], target)
        row["timed_at"] = datetime.now(timezone.utc).isoformat()
    # Verify fresh results even on a cache hit, and verify that replay
    # restores inputs overwritten by a previous forward or backward.
    reset.replay()
    final = run()
    check(captured if sig["replay"] == "graph" else final, expected, dtype)
