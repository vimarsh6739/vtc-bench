"""Validate warmed dispatch, then measure replayed CUDA work with kernel boundaries."""

import hashlib
from statistics import median
from unittest.mock import patch

import torch

LIMITS = {
    "fp64": (1e-11, 1e-10),
    "fp32": (3e-6, 1e-5),
    "tf32": (0.002, 0.005),  # same number of mantissa bits as FP16
    "fp16": (0.002, 0.005),
    "bf16": (0.008, 0.016),
}


def fingerprint(tensors):
    digest = hashlib.sha256()
    for x in tensors:
        digest.update(str((tuple(x.shape), x.stride(), x.dtype)).encode())
        digest.update(x.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def check(actual, expected, precision):
    if actual.keys() != expected.keys() or not actual:
        raise AssertionError(f"Unexpected outputs {actual.keys()}, expected {expected.keys()}")
    errors = {}
    for key, y in actual.items():
        ref = expected[key]
        if y.shape != ref.shape or ref.dtype != torch.float64:
            raise AssertionError(f"{key} needs a matching FP64 oracle")
        value = y.detach().double().cpu()
        # Packed lattices encode missing scores as -inf. The CPU oracle
        # specifies every sentinel. A different mask or any NaN must fail.
        if key in ("target", "blank") and torch.isneginf(ref).any():
            missing = torch.isneginf(ref)
            if not torch.equal(torch.isneginf(value), missing):
                raise AssertionError(f"{key} has an incorrect pruned-lattice mask")
            ref = ref.masked_fill(missing, 0)
            value = value.masked_fill(missing, 0)
        diff = value - ref
        l2 = float(diff.norm() / ref.norm().clamp_min(1e-30))
        linf = float(diff.abs().max() / ref.abs().max().clamp_min(1e-30))
        limits = LIMITS[precision]
        if not (l2 <= limits[0] and linf <= limits[1]):
            raise AssertionError(
                f"{key} failed FP64 check, relative L2={l2:.4g} Linf={linf:.4g}, limits={limits}"
            )
        errors[key] = {"l2": l2, "linf": linf, "max_abs": float(diff.abs().max())}
    return errors


def describe(kernel, grid, args):
    meta = kernel.metadata
    return {
        "name": kernel.name,
        "grid": list(grid),
        "scalars": [a for a in args if isinstance(a, (int, float))],
        "warps": meta.num_warps,
        "stages": meta.num_stages,
        "shared": meta.shared,
        "global_scratch_bytes_per_program": getattr(meta, "global_scratch_size", None),
        "registers": kernel.n_regs,
        "spills": kernel.n_spills,
        "cubin_sha256": hashlib.sha256(kernel.asm["cubin"]).hexdigest(),
    }


def validate_launches(case, launches, generated):
    forward = tuple(k["name"] for k in launches["forward"])
    backward = tuple(k["name"] for k in launches["backward"])
    if forward != (case.primal,):
        raise RuntimeError(f"Unexpected forward dispatch {forward}")
    if generated:
        count = case.reverse_count() if getattr(case, "reverse_count", None) else 1
        names = ("revdiffe" + case.primal,) * count
        if backward != names:
            raise RuntimeError(f"Expected {count} VTC reverse launches of {case.primal}, got {backward}")
    elif backward != case.backward:
        raise RuntimeError(f"Expected {case.backward}, got {backward}")


def outputs(values):
    return values if isinstance(values, tuple) else (values,)


def evaluate(case, generated, seed, phases):
    from triton.compiler.compiler import CompiledKernel

    inputs = {k: x.cuda().requires_grad_(k in case.active) for k, x in case.tensors.items()}
    active = tuple(inputs[k] for k in case.active)

    def forward():
        return outputs(case.forward(**inputs))

    # Discover the actual output layout and dtypes, independently of the oracle.
    initial = forward()
    rng = torch.Generator().manual_seed(seed + 1)
    if case.dyadic_seeds:
        seeds = tuple((torch.randint(-5, 6, y.shape, generator=rng) / 8).to(y.dtype).cuda() for y in initial)
    else:
        seeds = tuple(torch.randn(y.shape, generator=rng).to(y.dtype).cuda() for y in initial)
    observed = (*inputs.values(), *seeds)
    before = fingerprint(observed)
    if before != fingerprint((*case.tensors.values(), *seeds)):
        raise AssertionError("Forward changed an input")

    def backward(ys, incoming=seeds):
        return torch.autograd.grad(ys, active, incoming, retain_graph=True)

    def result(ys, grads):
        return dict(zip((*case.outputs, *("d_" + k for k in case.active)), (*ys, *grads), strict=True))

    fp64 = {
        k: (x.double() if x.is_floating_point() else x).requires_grad_(k in case.active)
        for k, x in case.tensors.items()
    }
    expected_ys = outputs(case.reference(**fp64))
    expected_grads = torch.autograd.grad(
        expected_ys, [fp64[k] for k in case.active], tuple(x.cpu().double() for x in seeds)
    )
    expected = {k: x.detach() for k, x in result(expected_ys, expected_grads).items()}

    # Include the first call in correctness checks to catch dirty autotuning buffers.
    check(result(initial, backward(initial)), expected, case.precision)
    launches = {"forward": [], "backward": []}
    original = CompiledKernel.launch_metadata

    def observe(kernel, grid, stream, *args):
        launches[phase].append(describe(kernel, grid, args))
        return original(kernel, grid, stream, *args)

    with patch.object(CompiledKernel, "launch_metadata", observe):
        phase = "forward"
        ys = forward()
        phase = "backward"
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
        grads = backward(ys)
        peak_extra_bytes = torch.cuda.max_memory_allocated() - baseline
    validate_launches(case, launches, generated)
    values = result(ys, grads)
    errors = check(values, expected, case.precision)
    if case.deterministic:
        warmed = fingerprint((*initial, *grads))
    for g in backward(ys, tuple(torch.zeros_like(x) for x in seeds)):
        if torch.count_nonzero(g):
            raise AssertionError("A zero seed produced a nonzero gradient")
    repeated = result(ys, backward(ys))
    check(repeated, expected, case.precision)
    if case.deterministic and warmed != fingerprint(repeated.values()):
        raise AssertionError("Expected bitwise repeatability for the output and all gradients")

    def step():
        out = forward()
        return result(out, backward(out))

    timings = {}
    for phase in phases:
        names = [k["name"] for k in launches["backward"]]
        if phase == "backward":
            run = lambda: result(ys, backward(ys))
        else:
            names = [case.primal, *names]
            run = step
        timings[phase] = measure(run, names, expected, case.precision, case.compare_kernel)
    if before != fingerprint(observed):
        raise AssertionError("An input or cotangent was modified")
    signature = {
        "inputs": before,
        "tensors": {
            k: {"shape": list(x.shape), "dtype": str(x.dtype), "stride": list(x.stride())}
            for k, x in inputs.items()
        },
        "outputs": {k: {"shape": list(y.shape), "dtype": str(y.dtype)} for k, y in values.items()},
        "parameters": case.parameters,
        "active": list(case.active),
        "precision": case.precision,
        "deterministic": case.deterministic,
        "compare_kernel": case.compare_kernel,
        "limits": list(LIMITS[case.precision]),
    }
    return {
        "signature": signature,
        "launches": launches,
        "errors": errors,
        "timings": timings,
        "backward_peak_extra_bytes": peak_extra_bytes,
    }


PROFILER_START_MARKERS = 32


def profile(graph, repeats):
    from torch.profiler import ProfilerActivity
    from torch.profiler import profile as capture

    torch.cuda.synchronize()
    with capture(activities=[ProfilerActivity.CUDA]) as trace:
        # As in Liger, Kineto may omit the first launches after profiling
        # a different graph. Require a visible boundary before the graph.
        for _ in range(PROFILER_START_MARKERS):
            torch.cuda._sleep(1)
        for _ in range(repeats):
            graph.replay()
        torch.cuda.synchronize()
    events = sorted(
        (e for e in trace.events() if e.device_type == torch.autograd.DeviceType.CUDA),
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


def replay_times(events, pattern, replays, start, retained):
    """Return the phase median and one median per event position in the same window."""
    if [e.name for e in events] != pattern * replays:
        raise RuntimeError("CUDA launch sequence changed across replays")
    width = len(pattern)
    window = [events[i * width : (i + 1) * width] for i in range(start, start + retained)]
    phase = median(max(e.time_range.end for e in group) - group[0].time_range.start for group in window)
    durations = [median(e.time_range.elapsed_us() for e in column) for column in zip(*window, strict=True)]
    return phase, durations


def measure(run, triton_names, expected, precision, compare_kernel):
    """Measure a warmed graph and, where unambiguous, the single Triton kernel."""
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        captured = run()
    graph.replay()
    check(captured, expected, precision)
    pattern = [e.name for e in profile(graph, 1)]
    names = [n for n in pattern if n in triton_names]
    if names != triton_names:
        raise RuntimeError(f"Unexpected CUDA trace {pattern}, expected Triton calls {triton_names}")

    runs = {"phase": []}
    if compare_kernel and len(names) == 1:
        runs["kernel"] = []
        target = pattern.index(names[0])
    groups, warmups, replays, retained = 3, 5, 59, 17
    start = (replays - retained) // 2
    event_runs = []
    for _ in range(groups):
        for _ in range(warmups):
            graph.replay()
        events = profile(graph, replays)
        phase, durations = replay_times(events, pattern, replays, start, retained)
        runs["phase"].append(phase)
        event_runs.append(durations)
        if "kernel" in runs:
            runs["kernel"].append(durations[target])
    check(captured, expected, precision)
    return {
        "events": pattern,
        "event_runs_us": event_runs,
        "runs_us": runs,
        "profiler_start_markers": PROFILER_START_MARKERS,
        "groups": groups,
        "warmups_per_group": warmups,
        "replays_per_group": replays,
        "median_window": [start, start + retained],
    }
