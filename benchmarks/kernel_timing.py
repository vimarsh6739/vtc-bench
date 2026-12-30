"""Use the same CUDA activity boundary for tuning and reporting timings."""

import hashlib
import shutil
import subprocess
from contextlib import contextmanager
from functools import cache
from importlib.metadata import distribution
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch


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
    """Record the actual compiler artifacts and the process-wide fusion policy."""
    from triton import knobs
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
        "fp_fusion": {
            "allowed": knobs.language.allow_fp_fusion,
            "default": knobs.language.default_fp_fusion,
            "enabled_by_default": knobs.language.fp_fusion_enabled(None),
        },
    }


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

    # A key may omit the sequence length or other dimensions affecting
    # register pressure. Keep repeated launches warm within this case only.
    # VTC makes a new search object per invocation, sharing its cache dict.
    # Hold a strong reference to each original to prevent recycling its id.
    caches = {}
    original_run = Autotuner.run

    def run(self, *args, **kwargs):
        cache = self.cache
        self.cache = caches.setdefault(id(cache), (cache, {}))[1]
        try:
            return original_run(self, *args, **kwargs)
        finally:
            self.cache = cache

    # The disk cache also omits the timing policy.
    def measure(self, tuning_key, configs, bench_fn):
        bench_fn()
        return False

    def time_candidate(call, quantiles):
        return score(call, quantiles, record=record)

    with (
        patch.object(Autotuner, "run", run),
        patch.object(Autotuner, "do_bench", property(lambda self: time_candidate)),
        patch.object(Autotuner, "check_disk_cache", measure),
    ):
        yield
