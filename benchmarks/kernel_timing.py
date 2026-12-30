"""Use the same CUDA activity boundary for tuning and reporting timings."""

from contextlib import contextmanager
from unittest.mock import patch


def trial(events, name, replays, trim, quantiles):
    """Exclude resets, hooks and copies even if their number varies by candidate."""
    names = [e.name for e in events]
    width, tail = divmod(len(names), replays)
    pattern = names[:width]
    if tail or pattern.count(name) != 1 or names != pattern * replays:
        raise RuntimeError(f"Expected one {name} per replay, saw {pattern}")
    index = pattern.index(name)
    values = sorted(events[i * width + index].time_range.elapsed_us() for i in range(trim, replays - trim))
    if not values or not all(0 < value < float("inf") for value in values):
        raise RuntimeError(f"Invalid duration for {name}")
    # Triton's benchmark callback returns milliseconds, with the median first.
    return [values[round(q * (len(values) - 1))] / 1000 for q in quantiles]


def profile(run, replays):
    """Discard a trace without a start marker and retry the entire batch."""
    from liger.measurement import profile as capture

    for attempt in range(3):
        try:
            return capture(run, replays)
        except RuntimeError as error:
            if attempt == 2 or str(error) != "Missing CUDA profiler start marker":
                raise


def score(call, quantiles, *, record=None):
    import torch
    from triton.compiler.compiler import CompiledKernel
    from triton.testing import cuda_graph_without_gc

    launches = []
    original = CompiledKernel.launch_metadata

    def observe(kernel, grid, *args, **kwargs):
        launches.append((kernel, grid))
        return original(kernel, grid, *args, **kwargs)

    with patch.object(CompiledKernel, "launch_metadata", observe):
        call()
    if len(launches) != 1:
        raise RuntimeError(f"Expected one Triton launch per candidate, saw {len(launches)}")
    kernel, grid = launches[0]
    graph = torch.cuda.CUDAGraph()
    with cuda_graph_without_gc(graph, stream=torch.cuda.current_stream()):
        call()
    for _ in range(5):
        graph.replay()
    times = trial(profile(graph.replay, 29), kernel.name, 29, 6, quantiles)
    if record is not None:
        record(kernel, grid, times[0] * 1000)
    return times


@contextmanager
def kernel_timing(record=None):
    """Scope the override to an isolated worker and bypass prior timing caches."""
    from triton.runtime.autotuner import Autotuner

    # Both the handwritten Autotuner and VTC's derived search call do_bench.
    # Their ordinary config keys omit the timing policy. Keep the in-process
    # cache, but avoid reading or writing measurements from other policies.
    def measure(self, tuning_key, configs, bench_fn):
        bench_fn()
        return False

    def time_candidate(call, quantiles):
        return score(call, quantiles, record=record)

    with (
        patch.object(Autotuner, "do_bench", property(lambda self: time_candidate)),
        patch.object(Autotuner, "check_disk_cache", measure),
    ):
        yield
