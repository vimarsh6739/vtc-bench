"""Run the fork's numerical wrapper tests and check which Triton kernels ran."""

import os
import sys
from pathlib import Path
from unittest.mock import patch

if __package__:
    from .cases import OPERATORS
else:
    from cases import OPERATORS


def components(test, params):
    """Return expected training primals for this public or raw entry point."""
    if test == "test_vtc_chunk_scan":
        return {"chunk-scan"} if params["mode"] in ("mixed", "packed") else {"chunk-scan", "bmm"}
    if test in ("test_siso_vjp", "test_siso_optional_states"):
        return {"siso"} if params.get("raw") else {"siso", "angle-dt"}
    if test in ("test_generated_ssd", "test_split_ssd"):
        ops = {"chunk-cumsum", "chunk-state", "state-passing", "bmm", "chunk-scan"}
        if test == "test_split_ssd":
            ops.add("swiglu")
            if params["norm"]:
                ops.add("gated-norm")
        return ops
    raise ValueError(f"Unrecognized test {test}")


def check(names, components):
    # Each test exercises several seeds and may autotune. Check membership
    # here. The paired runner checks multiplicity on warmed launches.
    primals = {OPERATORS[op][0] for op in components}
    expected = primals | {"revdiffe" + name for name in primals}
    if names != expected:
        raise AssertionError(f"Missing {sorted(expected - names)}, unexpected {sorted(names - expected)}")


def main():
    import pytest

    os.environ["TRITON_F32_DEFAULT"] = "ieee"
    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    fork = Path(__file__).resolve().parents[2] / "mamba-vtc"
    os.chdir(fork)
    sys.path.insert(0, str(fork))
    from triton.compiler.compiler import CompiledKernel

    class VerifyLaunches:
        @pytest.hookimpl(wrapper=True)
        def pytest_runtest_call(self, item):
            expected = components(item.originalname, item.callspec.params)
            original = CompiledKernel.launch_metadata
            names = set()

            def observe(kernel, *args, **kwargs):
                names.add(kernel.name)
                return original(kernel, *args, **kwargs)

            with patch.object(CompiledKernel, "launch_metadata", observe):
                result = yield
            check(names, expected)
            print(item.name, "observed forward and generated reverse for", ", ".join(sorted(expected)))
            return result

    suites = ["chunk_scan", "combined_ssd", "split", "siso"]
    tests = [f"tests/ops/triton/test_vtc_{name}.py" for name in suites]
    raise SystemExit(
        pytest.main(["-q", "-s", "--tb=short", *tests, *sys.argv[1:]], plugins=[VerifyLaunches()])
    )


if __name__ == "__main__":
    main()
