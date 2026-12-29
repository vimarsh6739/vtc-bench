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


def measure(call, target, check, repetitions):
    """Record only replays. Separate the entire graph span from a single kernel."""
    from torch.profiler import ProfilerActivity, profile

    graph, captured = capture_graph(call)
    graph.replay()
    check(captured)
    samples = {"graph": []}
    if target:
        samples["kernel"] = []
    pattern = None
    for _ in range(3):
        for _ in range(5):
            graph.replay()
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as capture:
            for _ in range(repetitions):
                graph.replay()
            torch.cuda.synchronize()
        events = sorted(
            (e for e in capture.events() if e.device_type == torch.autograd.DeviceType.CUDA),
            key=lambda e: e.time_range.start,
        )
        size, remainder = divmod(len(events), repetitions)
        if not size or remainder:
            raise RuntimeError("Incomplete CUDA event capture. Check CUPTI availability.")
        if pattern is None:
            pattern = [e.name for e in events[:size]]
        if [e.name for e in events] != pattern * repetitions:
            raise RuntimeError("CUDA launch sequence changed between graph replays")
        if target and pattern.count(target) != 1:
            raise RuntimeError(f"Expected one {target} per replay, got {pattern}")
        trial = {label: [] for label in samples}
        for i in range(repetitions):
            group = events[i * size : (i + 1) * size]
            trial["graph"].append(max(e.time_range.end for e in group) - group[0].time_range.start)
            if target:
                trial["kernel"].append(group[pattern.index(target)].time_range.elapsed_us())
        for label in samples:
            samples[label].append(median(trial[label]))
    check(captured)
    return dict(
        timer="cuda-graph-profiler",
        events=pattern,
        runs_us=samples,
        median_us={k: median(v) for k, v in samples.items()},
    )


def measure_host_step(call, check, repetitions):
    """Include the host synchronization in forward for APIs that require one."""
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    samples = []
    for _ in range(3):
        for _ in range(5):
            call()
        torch.cuda.synchronize()
        trial = []
        for _ in range(repetitions):
            start.record()
            captured = call()
            end.record()
            end.synchronize()
            trial.append(start.elapsed_time(end) * 1000)
        check(captured)
        samples.append(median(trial))
    return dict(
        timer="eager-cuda-events",
        runs_us={"step": samples},
        median_us={"step": median(samples)},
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
        call = run_backward if mode == "backward" else run_step
        target = backward_names[0] if mode == "backward" and spec.single else None
        if op == "helion-split" and mode == "step":
            row.update(measure_host_step(call, check, repetitions))
        else:
            row.update(measure(call, target, check, repetitions))
    if before != fingerprint(inputs.values()) or seed_hash != fingerprint(seeds):
        raise AssertionError("Input or cotangent mutated")
    return row
