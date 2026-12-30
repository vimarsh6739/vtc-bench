"""Numerical checks and launch inspection in a single checkout's worker."""

import hashlib
import math
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch
from triton.compiler.compiler import CompiledKernel

from cases import make_case
from registry import OPS

# Both norm tests apply independently to every output and every input gradient.
LIMITS = {
    torch.float8_e4m3fn: (0, 0),
    torch.float32: (1e-5, 3e-5),
    torch.float16: (0.002, 0.005),
    torch.bfloat16: (0.008, 0.016),
}


def fingerprint(tensors):
    digest = hashlib.sha256()
    for t in tensors:
        digest.update(str((tuple(t.shape), t.stride(), t.dtype)).encode())
        digest.update(t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def outputs(ys):
    return ys if isinstance(ys, tuple) else (ys,)


def compare(actual, expected, exact, *, failures=None, stage=None):
    if not actual or actual.keys() != expected.keys():
        raise AssertionError("Missing output or input gradient")
    errors = {}
    for name, y in actual.items():
        ref = expected[name].detach()
        if y.shape != ref.shape or ref.dtype != torch.float64:
            raise AssertionError(f"{name} shape {y.shape}, expected {ref.shape} in FP64")
        host = y.detach().cpu()
        diff = host.double() - ref
        peak = float(diff.abs().max()) if y.numel() else 0
        l2 = float(diff.norm() / ref.norm().clamp_min(1e-30))
        linf = peak / max(float(ref.abs().max()), 1e-30) if y.numel() else 0
        limits = (0, 0) if exact else LIMITS[y.dtype]
        errors[name] = dict(l2=l2, linf=linf, max_abs=peak, limits=limits)
        if y.dtype == torch.float8_e4m3fn:
            # The two zeros have equal numeric values but different codes.
            codes = ref.to(y.dtype).view(torch.uint8)
            errors[name]["code_mismatches"] = int((host.view(torch.uint8) != codes).sum())
        if not (l2 <= limits[0] and linf <= limits[1]) or errors[name].get("code_mismatches"):
            # Preserve numerical failures in check-only JSON so a reference
            # mismatch cannot hide the other arm. Never time a failing pair.
            if failures is None or not all(math.isfinite(x) for x in (l2, linf, peak)):
                raise AssertionError(
                    f"{name} failed FP64 comparison, relative L2={l2:.5g}, Linf={linf:.5g}, "
                    f"limits={limits}, worst absolute error={peak:.5g}, "
                    f"code mismatches={errors[name].get('code_mismatches', 0)}"
                )
            failures.append(dict(output=name, stage=stage, **errors[name]))
    return errors


def specialization(source):
    # Triton 3.9 represents a constexpr by its path through the parameter
    # list. Record the actual tile, flags and constants used after tuning.
    result = {}
    for index, value in source.constants.items():
        first, *rest = index
        name = source.fn.arg_names[first] + "".join(f"[{i}]" for i in rest)
        result[name] = value if isinstance(value, (int, float, bool, str)) or value is None else str(value)
    return result


def describe(kernel, grid, phase):
    fn = kernel.src.fn
    return dict(
        source="/".join(Path(fn.file_name).parts[-2:]),
        line=fn.def_file_line_number,
        name=kernel.name,
        phase=phase,
        grid=list(grid),
        constants=specialization(kernel.src),
        ctas=kernel.metadata.num_ctas,
        warps=kernel.metadata.num_warps,
        stages=kernel.metadata.num_stages,
        registers=kernel.n_regs,
        shared=kernel.metadata.shared,
        scratch_per_program=getattr(kernel.metadata, "global_scratch_size", 0),
        # The proof identifies candidates for borrowing. Alignment,
        # layout and alias checks at launch can still force a private copy.
        vtc_readonly_seeds=sorted(getattr(kernel.metadata, "vtc_readonly_seeds", ())),
        vtc_unused_args=sorted(getattr(kernel.metadata, "vtc_unused_args", ())),
        vtc_unused_outputs=sorted(getattr(kernel.metadata, "vtc_unused_outputs", ())),
        spills=kernel.n_spills,
        cubin=hashlib.sha256(kernel.asm["cubin"]).hexdigest(),
    )


def capture_graph(call):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        captured = call()
    return graph, captured


def validate_replays(call, check, scope, *, eager=False):
    """Exercise the same path used for timing, without collecting times."""
    if not eager:
        graph, result = capture_graph(call)
    for i in range(3):
        if eager:
            result = call()
        else:
            graph.replay()
        check(result, f"{scope}-replay-{i + 1}")
    return {"backend": "eager" if eager else "cuda-graph", "count": 3}


def timed_event_indices(pattern, forward_names, backward_names):
    """Match the checked launches in order, including repeated names."""
    targets = [*forward_names, *backward_names]
    indices = [i for i, name in enumerate(pattern) if name in targets]
    if [pattern[i] for i in indices] != targets:
        raise RuntimeError(f"Expected CUDA launches {targets}, got {pattern}")
    if not backward_names:
        # The four addmm references use ATen reductions and GEMMs with
        # no caller-allocated gradient buffers. Include their entire device
        # sequence, including library-internal work, after the primal.
        start = indices[-1] + 1 if indices else 0
        if start == len(pattern):
            raise RuntimeError("Missing ATen backward events")
        indices.extend(range(start, len(pattern)))
    return indices


def replay_groups(events, repetitions, *, eager):
    """Require complete measured replays even if CUPTI missed the start of warmup."""
    events = sorted(events, key=lambda e: e.time_range.start)
    device = [e for e in events if e.device_type == torch.autograd.DeviceType.CUDA]
    if eager:
        size, remainder = divmod(len(device), repetitions)
        if not size or remainder:
            raise RuntimeError("Incomplete eager CUDA event capture")
        return [device[i : i + size] for i in range(0, len(device), size)]

    # Kineto assigns each graph launch's correlation ID to all its device
    # events. Exclude only the last warmup, even if its first event is absent.
    launches = [e.id for e in events if e.name.startswith("cudaGraphLaunch")]
    if len(launches) != repetitions + 1 or len(set(launches)) != len(launches):
        raise RuntimeError("Incomplete CUDA graph launch capture. Check CUPTI availability.")
    groups = {key: [] for key in launches[1:]}
    for event in device:
        if event.id == launches[0]:
            continue
        if event.id not in groups:
            raise RuntimeError(f"Unexpected device event outside graph replay: {event.name}")
        groups[event.id].append(event)
    if not all(groups.values()):
        raise RuntimeError("Missing device events for a measured CUDA graph replay")
    return list(groups.values())


def measure(call, forward_names, backward_names, scope, check, repetitions, *, eager=False):
    """Replay the complete computation, timing just the selected device events."""
    from torch.profiler import ProfilerActivity, profile

    if eager:
        # Helion split reads two offsets on the host in its forward.
        replay = call
    else:
        graph, captured = capture_graph(call)

        def replay():
            graph.replay()
            return captured

    check(replay())
    samples = []
    pattern = None
    for _ in range(3):
        for _ in range(5 if eager else 4):
            replay()
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as capture:
            if not eager:
                # Long suites can lose the first device event when the
                # profiler starts. Keep the fifth warmup inside the capture.
                replay()
                torch.cuda.synchronize()
            for _ in range(repetitions):
                result = replay()
            torch.cuda.synchronize()
        groups = replay_groups(capture.events(), repetitions, eager=eager)
        if pattern is None:
            pattern = [e.name for e in groups[0]]
            indices = timed_event_indices(pattern, forward_names, backward_names)
        if any([e.name for e in group] != pattern for group in groups):
            raise RuntimeError("CUDA launch sequence changed between replays")
        # Sum within each replay so a multi-launch derivative contributes
        # one observation. Never subtract a separately estimated fill time.
        samples.append(median(sum(group[i].time_range.elapsed_us() for i in indices) for group in groups))
        check(result)
    return dict(
        timer="eager-kernel-events" if eager else "cuda-graph-kernel-events",
        events=pattern,
        timed_event_indices=indices,
        runs_us={scope: samples},
        median_us={scope: median(samples)},
    )


def evaluate(op, config, dtype, seed, generated, mode, repetitions, check_replays=False):
    if op in ("ln-dropout-rng", "ln-dropout"):
        from generative_recommenders.ops.triton import triton_hstu_linear as linear

        # Select the portable packed-mask implementation even on cards
        # outside the datacenter Blackwell dispatch predicate.
        packed = op == "ln-dropout-rng"
        with (
            patch.object(linear, "is_sm100_plus", return_value=packed),
            patch.object(linear, "COMPUTE_OUTPUT_LN_FAST_DROPOUT", config == "fast"),
        ):
            result = _evaluate(op, config, dtype, seed, generated, mode, repetitions, check_replays)
            result["dispatch"] = "packed-mask" if packed else "inline-rng"
            return result
    if op in ("tensor-concat", "tensor-split"):
        # These wrappers have no explicit single-row entry point. The predicate
        # also controls the inverse kernel in the handwritten backward.
        from generative_recommenders.ops.triton import triton_jagged_tensors

        with patch.object(triton_jagged_tensors, "is_sm100_plus", return_value=False):
            result = _evaluate(op, config, dtype, seed, generated, mode, repetitions, check_replays)
            result["dispatch"] = "single-row"
            return result
    return _evaluate(op, config, dtype, seed, generated, mode, repetitions, check_replays)


def _evaluate(op, config, dtype, seed, generated, mode, repetitions, check_replays):
    spec = OPS[op]
    torch.manual_seed(seed)
    case = make_case(op, config, getattr(torch, dtype), seed, generated=generated)
    active = case.active or tuple(k for k, t in case.tensors.items() if t.is_floating_point())

    def to_cuda(t):
        # A normal .cuda() copy compacts gapped views. Keep the original
        # row strides for the padded-layout regressions.
        if t.is_contiguous():
            return t.cuda()
        return torch.empty_strided(t.shape, t.stride(), dtype=t.dtype, device="cuda").copy_(t)

    inputs = {k: to_cuda(v).requires_grad_(k in active) for k, v in case.tensors.items()}
    # The frozen SwiGLU and row quantizer have only a forward. Still
    # check their primals and use the same input and seed fingerprints.
    differentiated = active if generated or spec.paired else ()
    leaves = tuple(inputs[k] for k in differentiated)
    oracle_inputs = {
        k: v.double().requires_grad_(k in active) if v.is_floating_point() else v
        for k, v in case.tensors.items()
    }
    oracle_out = outputs(case.oracle(*oracle_inputs.values()))
    before = fingerprint(inputs.values())

    def forward():
        return outputs(case.forward(*inputs.values()))

    def tensors(ys, gs, *, oracle=False):
        extra = case.auxiliary(ys if oracle else None) if case.auxiliary else {}
        return {
            **extra,
            **{f"y{i}": y for i, y in enumerate(ys)},
            **{f"d_{k}": g for k, g in zip(differentiated, gs, strict=True)},
        }

    ys = forward()
    source = torch.Generator().manual_seed(seed + 1)
    seeds = tuple(torch.randn(y.shape, generator=source).to(y.dtype).cuda() for y in ys)
    seed_hash = fingerprint(seeds)
    pullback = outputs(case.gradient_oracle(*oracle_inputs.values())) if case.gradient_oracle else oracle_out
    expected = tensors(
        oracle_out,
        torch.autograd.grad(
            pullback, tuple(oracle_inputs[k] for k in differentiated), tuple(d.cpu().double() for d in seeds)
        )
        if differentiated
        else (),
        oracle=True,
    )

    def backward(out, upstream=seeds):
        if not differentiated:
            if any(y.requires_grad for y in out):
                raise AssertionError("The reference now has a training path. Review the contract.")
            return tensors(out, ())
        return tensors(out, torch.autograd.grad(out, leaves, upstream, retain_graph=True))

    failures = [] if mode == "check" else None

    def check(actual, stage="timing"):
        return compare(actual, expected, case.exact, failures=failures, stage=stage)

    # Check the very first call as well as the hot path. A tuning trial can
    # leave a nonzero shadow even when a cached call would have been correct.
    saved = fingerprint(ys)
    check(backward(ys), "first")
    if fingerprint(ys) != saved or fingerprint(seeds) != seed_hash or fingerprint(inputs.values()) != before:
        raise AssertionError("The first launch modified an input, output or seed")
    if differentiated:
        zero = tuple(torch.zeros_like(y) for y in ys)
        for key, value in backward(ys, zero).items():
            if key.startswith("d_"):
                torch.testing.assert_close(value, torch.zeros_like(value), atol=0, rtol=0)
        check(backward(ys), "after-zero")
        if fingerprint(ys) != saved or any(torch.count_nonzero(d) for d in zero):
            raise AssertionError("Backward modified a primal output or a zero seed")

    launches = []
    original = CompiledKernel.launch_metadata

    def observe(kernel, grid, stream, *args):
        launches.append(describe(kernel, grid, phase))
        return original(kernel, grid, stream, *args)

    with patch.object(CompiledKernel, "launch_metadata", observe):
        phase = "forward"
        ys = forward()
        phase = "backward"
        actual = backward(ys)
    errors = check(actual, "warmed")
    forward_names = [k["name"] for k in launches if k["phase"] == "forward"]
    backward_names = [k["name"] for k in launches if k["phase"] == "backward"]
    matches = [k for k in launches if k["phase"] == "forward" and k["name"] == spec.primal]
    if tuple(forward_names) != (*spec.setup, spec.primal):
        raise AssertionError(f"Unexpected forward launches for {op}: {forward_names}")
    if len(matches) != 1 or matches[0]["source"] != spec.source:
        raise AssertionError(f"Expected {spec.source}:{spec.primal} in {forward_names}, got {matches}")
    if generated:
        if (
            len(backward_names) != 1
            or not backward_names[0].startswith("revdiffe")
            or spec.primal not in backward_names[0]
            or launches[-1]["source"] != spec.source
        ):
            raise AssertionError(f"Unexpected generated reverse for {spec.primal}: {backward_names}")
    else:
        source = spec.backward_source or spec.source
        expected_ref = [(source, name) for name in spec.reference(config)]
        observed_ref = [(k["source"], k["name"]) for k in launches if k["phase"] == "backward"]
        if observed_ref != expected_ref:
            raise AssertionError(f"Expected {expected_ref}, got {observed_ref}")
    row = dict(
        op=op,
        config=config,
        dtype=dtype,
        seed=seed,
        active=active,
        contract=spec.contract,
        single_backward=spec.single,
        inputs=before,
        seeds=seed_hash,
        layout={
            k: dict(shape=list(t.shape), strides=list(t.stride()), dtype=str(t.dtype))
            for k, t in inputs.items()
        },
        outputs={k: dict(shape=list(t.shape), dtype=str(t.dtype)) for k, t in actual.items()},
        errors=errors,
        validation_failures=failures if failures is not None else [],
        launches=launches,
    )

    def run_backward():
        return backward(ys)

    def run_step():
        return backward(forward())

    if check_replays and spec.paired:
        row["replays"] = {
            "backward": validate_replays(run_backward, check, "backward"),
            "step": validate_replays(run_step, check, "step", eager=op == "helion-split"),
        }
    if mode != "check":
        if not spec.paired:
            raise ValueError(f"{op} has no handwritten backward")
        step = mode == "step"
        scope = "step_kernels" if step else "kernel" if spec.single else "backward_kernels"
        row.update(
            measure(
                run_step if step else run_backward,
                forward_names if step else (),
                backward_names,
                scope,
                check,
                repetitions,
                eager=step and op == "helion-split",
            )
        )
    if before != fingerprint(inputs.values()) or seed_hash != fingerprint(seeds):
        raise AssertionError("Input or cotangent mutated")
    return row
