"""Shared helpers for benchmarking TTIR pass placement around AD."""
from contextlib import contextmanager
import hashlib
import importlib
from unittest.mock import patch


PLACEMENTS = ("none", "pre", "post", "both")


@contextmanager
def pass_placement(placement):
    """Select a placement for public AD calls during a single benchmark run."""
    if placement not in PLACEMENTS:
        raise ValueError(f"Unknown benchmark placement {placement!r}")

    ad = importlib.import_module("vtc._autodiff")
    original_key = ad._pipeline_cache_key

    def differentiate(primal, spec):
        if placement in ("pre", "both"):
            ad._optimize_ttir(primal)
        derivative = ad._run_enzyme(primal, spec)
        if placement in ("post", "both"):
            ad._optimize_ttir(derivative)
        return derivative

    def cache_key(spec):
        key, digest = original_key(spec)
        suffix = f":ttir-benchmark:{placement}"
        return key + suffix, hashlib.sha256((digest + suffix).encode()).hexdigest()

    with patch.object(ad, "_differentiate_ttir_module", differentiate), patch.object(ad, "_pipeline_cache_key", cache_key):
        yield


def reverse_transform_pipeline(module, placement):
    """Build a reverse-mode VTC pipeline using an MLIR Transform schedule."""
    import json
    from triton.runtime.cache import get_cache_manager

    # Retain VTC's pre- and post-AD passes in this explicit pipeline. Run
    # each transform before optimizing the resulting primal or derivative.
    reverse = "enzyme-triton-opt,enzyme-wrap{...},canonicalize,remove-unnecessary-enzyme-ops,canonicalize"
    lower = "enzyme-triton-opt,lower-enzyme-triton,canonicalize"
    if placement == "none":
        return f"{reverse},{lower}"

    # The filename is part of VTC's cache key. Include the schedule contents
    # so that changing a template or its specialization also changes the key.
    cache = get_cache_manager(hashlib.sha256(module.encode()).hexdigest())
    filename = "benchmark-transform.mlir"
    path = cache.get_file(filename) or cache.put(module, filename)
    transform = f"transform-preload-library{{transform-library-paths={json.dumps(path)}}},transform-interpreter"
    if placement == "before":
        return f"{transform},{reverse},{lower}"
    if placement == "after":
        return f"{reverse},{transform},{lower}"
    raise ValueError(f"Unknown transform placement {placement!r}")
