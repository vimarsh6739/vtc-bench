"""Independent FP64 checks, launch accounting and warmed GPU timing."""

from hashlib import sha256
import math
from statistics import median
from unittest.mock import patch


def tensors(value):
    return value if isinstance(value, tuple) else (value,)


def fingerprint(values):
    import torch

    digest = sha256()
    for x in values:
        digest.update(str((tuple(x.shape), x.stride(), x.dtype)).encode())
        digest.update(
            x.detach()
            .cpu()
            .contiguous()
            .reshape(-1)
            .view(torch.uint8)
            .numpy()
            .tobytes()
        )
    return digest.hexdigest()


def check(actual, expected, dtype):
    import torch

    if actual.keys() != expected.keys():
        raise AssertionError(f"Wrong outputs: {list(actual)} != {list(expected)}")
    limits = {
        torch.float64: (1e-11, 1e-10),
        torch.float32: (3e-6, 1e-5),
        torch.float16: (2e-3, 5e-3),
        torch.bfloat16: (8e-3, 1.6e-2),
    }
    errors = {}
    for name, value in actual.items():
        target = expected[name]
        if target.dtype in (torch.int64, torch.int32, torch.bool, torch.uint8):
            # Selection outputs are part of the contract even though they
            # receive no cotangent. Never round a large index through FP64.
            if value.dtype != target.dtype or not torch.equal(
                value.detach().cpu(), target
            ):
                raise AssertionError(
                    f"Wrong discrete output {name}, expected exact {target.dtype}"
                )
            errors[name] = dict(l2=0.0, linf=0.0, max_abs=0.0)
            continue
        if value.shape != target.shape or target.dtype != torch.float64:
            raise AssertionError(
                f"Expected FP64 reference for {name} of shape {tuple(value.shape)}"
            )
        delta = value.detach().cpu().double() - target
        l2 = (delta.norm() / target.norm().clamp_min(1e-30)).item()
        peak = (delta.abs().max() / target.abs().max().clamp_min(1e-30)).item()
        errors[name] = dict(l2=l2, linf=peak, max_abs=delta.abs().max().item())
        norm_limit, peak_limit = limits[dtype]
        if not (l2 <= norm_limit and peak <= peak_limit):
            raise AssertionError(
                f"{name} failed FP64 check, relative L2 {l2:.5g}, Linf {peak:.5g}"
            )
    return errors


def scalar_metadata(args):
    """Preserve legitimate infinite norm orders in strict JSON."""
    return [
        str(x) if isinstance(x, float) and not math.isfinite(x) else x
        for x in args
        if isinstance(x, (int, float))
    ]


def observe(fn):
    from triton.compiler.compiler import CompiledKernel

    launches = []
    compiled = []
    original = CompiledKernel.launch_metadata

    def record(kernel, grid, stream, *args):
        compiled.append(kernel)
        meta = kernel.metadata
        launches.append(
            dict(
                kernel=kernel.name,
                grid=list(grid),
                scalars=scalar_metadata(args),
                warps=meta.num_warps,
                stages=meta.num_stages,
                shared=meta.shared,
                cache_key=kernel.hash,
                scratch=getattr(meta, "global_scratch_size", 0),
                cubin=sha256(kernel.asm["cubin"]).hexdigest(),
            )
        )
        return original(kernel, grid, stream, *args)

    with patch.object(CompiledKernel, "launch_metadata", record):
        outputs = tensors(fn())
    # A new specialization (e.g. a tuple of constexpr addresses) may
    # acquire its CUDA handle only after launch_metadata returns.
    for entry, kernel in zip(launches, compiled, strict=True):
        entry.update(registers=kernel.n_regs, spills=kernel.n_spills)
    return outputs, launches


def verify_launches(launches, expected, generated, prefix="revdiffe"):
    if len(launches) != expected or any(
        (
            not k["kernel"].startswith(prefix)
            if generated
            else k["kernel"].startswith(("revdiffe", "fwddiffe"))
        )
        for k in launches
    ):
        raise RuntimeError(
            f"Expected {expected} {'VTC' if generated else 'handwritten'} launches, got {launches}"
        )


def separate_preprocess(launches, expected):
    head = launches[: len(expected)]
    names = tuple(k["kernel"] for k in head)
    if names != expected:
        raise RuntimeError(f"Expected preprocessing {expected}, observed {names}")
    return head, launches[len(expected) :]


def separate_postprocess(launches, expected):
    if not expected:
        return launches, []
    tail = launches[-len(expected) :]
    actual = tuple(item["kernel"] for item in tail)
    if actual != expected:
        raise RuntimeError(f"Expected postprocessing {expected}, observed {actual}")
    return launches[: -len(expected)], tail


class IncompleteTrace(RuntimeError):
    """No complete set of timing trials within one worker's capture budget."""


def complete_trials(capture, repeats, discarded):
    """Require three complete, identical traces, independently of durations."""
    pattern = None
    remaining = 3
    # CUDA activity collection occasionally drops a record or returns none.
    # Discard that entire capture, including its successful replays. A
    # different *complete* launch sequence must always fail the comparison.
    for attempt in range(1, 7):
        events, result = capture()
        n, rem = divmod(len(events), repeats)
        if not n or rem:
            discarded.append({"attempt": attempt, "events": len(events)})
            continue
        if pattern is None:
            pattern = [e.name for e in events[:n]]
        if [e.name for e in events] != pattern * repeats:
            raise RuntimeError("CUDA launches differ between replays")
        yield pattern, events, result
        remaining -= 1
        if remaining == 0:
            return
    raise IncompleteTrace(
        f"Incomplete CUDA captures for {repeats} replays after six attempts: {discarded}"
    )


def launch_indices(pattern, launches):
    """Match each observed Triton launch once, preserving order and multiplicity."""
    names = [launch["kernel"] for launch in launches]
    wanted = set(names)
    indices = [i for i, name in enumerate(pattern) if name in wanted]
    if not indices or [pattern[i] for i in indices] != names:
        raise RuntimeError(f"Expected Triton launches {names} in {pattern}")
    return indices


def kernel_trial(steps, indices):
    """Sum device durations within each replay before taking the median."""
    rows = [[s[i].time_range.elapsed_us() for i in indices] for s in steps]
    if (
        not rows
        or not indices
        or not all(0 < t < math.inf for row in rows for t in row)
    ):
        raise RuntimeError("Invalid Triton kernel duration")
    return median(map(sum, rows)), [median(col) for col in zip(*rows, strict=True)]


def time_step(
    step,
    launches,
    *,
    repeats,
    phase="backward",
    kernel_scope=True,
    capture_graph=True,
    kernel_only=False,
    measured=slice(None),
):
    """Profile the complete step. Attribute named Triton work separately."""
    import torch
    from torch.profiler import profile, ProfilerActivity

    scope = phase + "_kernels"
    if capture_graph:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            output = step()

        def replay():
            graph.replay()
            return output

        def duration(events):
            return max(e.time_range.end for e in events) - events[0].time_range.start

    else:
        # e.g. diag_embed_backward constructs device metadata on the host.
        # Keep this work in the measurement on both sides, without host gaps.
        phase += "_gpu"
        replay = step

        def duration(events):
            return sum(e.time_range.elapsed_us() for e in events)

    for _ in range(5):
        replay()
    torch.cuda.synchronize()
    target = launches[0]["kernel"] if kernel_scope and len(launches) == 1 else None
    runs = {scope if kernel_only else phase: []}
    per_launch = []
    if target and not kernel_only:
        runs["kernel"] = []

    def trace():
        # Synchronize the capture boundaries on the current stream. No work or
        # synchronization is inserted between consecutive replays.
        with profile(activities=[ProfilerActivity.CUDA]) as capture:
            # As in Liger, absorb dropped leading Kineto events before replay.
            for _ in range(32):
                torch.cuda._sleep(1)
            for _ in range(repeats):
                result = replay()
            torch.cuda.synchronize()
        events = sorted(
            (
                e
                for e in capture.events()
                if e.device_type == torch.autograd.DeviceType.CUDA
            ),
            key=lambda e: e.time_range.start,
        )
        start = 0
        while start < len(events) and "spin_kernel" in events[start].name:
            start += 1
        return (events[start:] if start else []), result

    discarded = []
    for pattern, events, result in complete_trials(trace, repeats, discarded):
        n = len(pattern)
        if target and not kernel_only and pattern.count(target) != 1:
            raise RuntimeError(f"Expected one {target} in {pattern}")
        trim = repeats // 4
        steps = [events[i * n : (i + 1) * n] for i in range(trim, repeats - trim)]
        if kernel_only:
            indices = launch_indices(pattern, launches)[measured]
            total, individual = kernel_trial(steps, indices)
            runs[scope].append(total)
            per_launch.append(individual)
            continue
        runs[phase].append(median(duration(s) for s in steps))
        if target:
            runs["kernel"].append(
                median(s[pattern.index(target)].time_range.elapsed_us() for s in steps)
            )
    timing = {
        "runs_us": runs,
        "events": pattern,
        "discarded_captures": discarded,
        "replays": repeats,
        "timing_mode": "cuda_graph" if capture_graph else "eager_gpu_sum",
    }
    if kernel_only:
        timing.update(
            kernel_only=True, event_indices=indices, launch_runs_us=per_launch
        )
    return timing, result


def evaluate(case, dtype, generated, seed, repeats, *, kernel_only=False):
    import torch

    if case.phase == "forward_backward":
        return evaluate_joint(case, dtype, seed, repeats, kernel_only=kernel_only)
    if case.phase == "forward_jvp":
        return evaluate_jvp(
            case, dtype, generated, seed, repeats, kernel_only=kernel_only
        )

    names = tuple(case.inputs)
    indices = [names.index(k) for k in case.active]
    inputs = tuple(case.inputs.values())
    args = tuple(x.cuda() for x in inputs)
    original = fingerprint(args)
    ref = tuple(
        x.detach().double() if x.is_floating_point() else x.detach() for x in inputs
    )
    leaves = [ref[i].requires_grad_() for i in indices]
    expected_y = tensors(case.reference(*ref))
    y_keys = [f"y{i}" for i in range(len(expected_y))]
    g_keys = [f"d{k}" for k in case.active]

    def named(keys, xs):
        return dict(zip(keys, xs, strict=True))

    def forward():
        return case.forward(*args)

    forward()  # compile and autotune
    ys, primals = observe(forward)
    if not primals:
        raise RuntimeError("Missing Triton primal")
    if fingerprint(args) != original:
        raise AssertionError("Forward modified an input")
    oracle_y = (
        expected_y
        if case.primal_reference is None
        else tensors(case.primal_reference(*ref))
    )
    errors = check(named(y_keys, ys), named(y_keys, oracle_y), dtype)
    rng = torch.Generator().manual_seed(seed + 1)
    seeds = tuple(
        torch.randn(ys[i].shape, generator=rng, dtype=torch.float32)
        .mul(case.cotangent_scale)
        .to(ys[i].dtype)
        .cuda()
        for i in case.differentiable
    )
    if case.match_output_strides:
        # Exercise the original strided backward with identical logical seeds.
        seeds = tuple(
            torch.empty_like(ys[i]).copy_(g)
            for i, g in zip(case.differentiable, seeds, strict=True)
        )
    expected_grad = torch.autograd.grad(
        tuple(expected_y[i] for i in case.differentiable),
        leaves,
        tuple(s.cpu().double() for s in seeds),
    )
    expected = named(g_keys, expected_grad)
    saved = fingerprint((*args, *ys, *seeds))

    def step():
        return tensors(case.backward(args, ys, seeds))

    warm = step()
    check(named(g_keys, warm), expected, dtype)
    if fingerprint((*args, *ys, *seeds)) != saved:
        raise AssertionError(
            "Warmup modified an input, saved output or upstream gradient"
        )
    zeros = tuple(torch.zeros_like(x) for x in seeds)
    zero_grad = tensors(case.backward(args, ys, zeros))
    if any(torch.count_nonzero(x) for x in (*zero_grad, *zeros)):
        raise AssertionError(
            "Zero cotangent produced stale contributions or was modified"
        )
    grads, launches = observe(step)
    replay = case.replay_launches if generated else 0
    preprocess, active_launches = separate_preprocess(
        launches, case.preprocess if generated else case.reference_preprocess
    )
    recomputation = active_launches[:replay]
    if replay:
        verify_launches(recomputation, replay, False)
    reverse, postprocess = separate_postprocess(
        active_launches[replay:], case.postprocess if generated else ()
    )
    verify_launches(
        reverse,
        case.generated_launches if generated else case.handwritten_launches,
        generated,
        "fwddiffe" if case.diagonal_jvp else "revdiffe",
    )
    errors.update(check(named(g_keys, grads), expected, dtype))
    row = dict(
        inputs=fingerprint((*args, *seeds)),
        cotangent_scale=case.cotangent_scale,
        primal_reference=(
            case.primal_reference.__name__ if case.primal_reference else "autograd"
        ),
        shapes={k: list(x.shape) for k, x in case.inputs.items()},
        types={k: str(x.dtype) for k, x in named(y_keys + g_keys, ys + grads).items()},
        active=case.active,
        kernel_scope=case.kernel_scope,
        forward=primals,
        recomputation=recomputation,
        derivative=reverse,
        diagonal_jvp=generated and case.diagonal_jvp,
        preprocess=preprocess,
        postprocess=postprocess,
        errors=errors,
    )
    if repeats:
        timing, replayed = time_step(
            step,
            launches,
            repeats=repeats,
            kernel_scope=case.kernel_scope,
            capture_graph=case.capture_graph,
            kernel_only=kernel_only,
            measured=slice(len(preprocess) + replay, len(launches) - len(postprocess)),
        )
        check(named(g_keys, replayed), expected, dtype)
        row.update(timing)
    if fingerprint((*args, *ys, *seeds)) != saved:
        raise AssertionError(
            "Backward modified an input, saved output or upstream gradient"
        )
    return row


def evaluate_jvp(case, dtype, generated, seed, repeats, *, kernel_only=False):
    """Compare equal joint value + tangent work with no saved-value inputs."""
    import torch

    cpu = tuple(case.inputs.values())
    rng = torch.Generator().manual_seed(seed + 1)
    directions = tuple(torch.randn(x.shape, generator=rng).to(x.dtype) for x in cpu)
    ref = torch.func.jvp(
        case.reference,
        tuple(x.double() for x in cpu),
        tuple(x.double() for x in directions),
    )
    args = tuple(x.cuda() for x in cpu)
    tangents = tuple(x.cuda() for x in directions)
    original = fingerprint((*args, *tangents))

    def step():
        return case.forward(*args, *tangents)

    def validate(pair):
        value, tangent = pair
        return check(dict(y=value, dy=tangent), dict(y=ref[0], dy=ref[1]), dtype)

    validate(step())
    zeros = tuple(torch.zeros_like(x) for x in tangents)
    value, tangent = case.forward(*args, *zeros)
    check(dict(y=value), dict(y=ref[0]), dtype)
    if any(torch.count_nonzero(t) for t in (tangent, *zeros)):
        raise AssertionError("Nonzero tangent for the zero direction")
    outputs, launches = observe(step)
    verify_launches(launches, 1 if generated else 2, generated, "fwddiffe")
    row = dict(
        inputs=original,
        shapes={k: list(x.shape) for k, x in case.inputs.items()},
        types=dict(y=str(outputs[0].dtype), dy=str(outputs[1].dtype)),
        active=tuple(case.inputs),
        joint=launches,
        errors=validate(outputs),
    )
    if repeats:
        timing, replayed = time_step(
            step, launches, repeats=repeats, phase=case.phase, kernel_only=kernel_only
        )
        validate(replayed)
        row.update(timing)
    if fingerprint((*args, *tangents)) != original:
        raise AssertionError("JVP modified an input or direction")
    return row


def evaluate_joint(case, dtype, seed, repeats, *, kernel_only=False):
    """Compare the joint value and VJP. Include the primal on both sides."""
    import torch

    cpu = tuple(case.inputs.values())
    args = tuple(x.cuda() for x in cpu)
    ref = {
        k: (x.double().detach() if x.is_floating_point() else x.detach())
        for k, x in case.inputs.items()
    }
    leaves = tuple(ref[key].requires_grad_() for key in case.active)
    value = case.reference(*ref.values())
    grad = torch.randn(
        value.shape, generator=torch.Generator().manual_seed(seed + 1)
    ).to(dtype)
    want = torch.autograd.grad(value, leaves, grad.double())
    keys = ("y", *("d" + name for name in case.active))
    expected = dict(zip(keys, (value, *want), strict=True))
    g = grad.cuda()
    original = fingerprint((*args, g))

    def step():
        return case.forward(*args, g)

    def validate(xs):
        return check(dict(zip(keys, xs, strict=True)), expected, dtype)

    validate(step())
    if fingerprint((*args, g)) != original:
        raise AssertionError("Joint warmup modified an input or seed")
    zero = torch.zeros_like(g)
    y, *grads = case.forward(*args, zero)
    check(dict(y=y), dict(y=value), dtype)
    if any(torch.count_nonzero(x) for x in (*grads, zero)):
        raise AssertionError("Nonzero VJP for the zero cotangent")
    out, launches = observe(step)
    row = dict(
        inputs=original,
        active=case.active,
        kernel_scope=False,
        shapes={k: list(x.shape) for k, x in case.inputs.items()},
        types=dict(zip(keys, (str(x.dtype) for x in out), strict=True)),
        joint=launches,
        errors=validate(out),
    )
    if repeats:
        timing, replayed = time_step(
            step,
            launches,
            repeats=repeats,
            phase=case.phase,
            kernel_scope=False,
            capture_graph=case.capture_graph,
            kernel_only=kernel_only,
        )
        validate(replayed)
        row.update(timing)
    if fingerprint((*args, g)) != original:
        raise AssertionError("Joint VJP modified an input or seed")
    return row
