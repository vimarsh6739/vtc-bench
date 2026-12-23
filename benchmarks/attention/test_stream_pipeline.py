"""The attention ablations must change only the requested optimizations."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from attention_vjp import attention_stream, launch, native_optimizations
from vtc import _autodiff


@pytest.mark.parametrize("case,bounded,options", [
    ("stream-rolled", False, " noalias-args=0,2,4,6 tensor-core-reduce=true"),
    ("stream-control", False, ""),
    ("stream-reload", False, " readonly-args=2,4"),
    ("stream-fp16-dot", False, " tensor-core-reduce=true"),
    ("stream-reload-fp16-dot", False, " readonly-args=2,4 tensor-core-reduce=true"),
    ("stream-bounded", True, " noalias-args=0,2,4,6 tensor-core-reduce=true"),
    ("stream-bounded-control", True, ""),
])
def test_stream_pipeline(case, bounded, options):
    tensors = [SimpleNamespace(shape=(1, 2, 128, 64)) for _ in range(3)]
    with patch.object(_autodiff._AutodiffKernel, "run", autospec=True) as run:
        launch(case, tensors, object(), [object() for _ in tensors], object(), causal=True)
    diff = run.call_args.args[0]
    assert diff.primal is attention_stream
    assert run.call_args.kwargs["UNROLL"] is False
    assert run.call_args.kwargs["BOUNDED"] is bounded
    assert (diff._pass_pipeline is None) == (case in ("stream-rolled", "stream-bounded"))
    assert not diff._opt.readonly_args
    # The benchmark allocates separate inputs, output and gradients.
    opt = replace(diff._opt, noalias_args=(0, 2, 4, 6)) if diff._pass_pipeline is None else diff._opt
    runtime = ("Q", "K", "V", "O")
    activities = ("enzyme_dup",) * 4
    spec = _autodiff._DiffSpec(diff._mode, runtime, activities, runtime, "test", None, False,
                               pass_pipeline=diff._pass_pipeline, opt=opt)
    pipeline = spec.pipeline("revdiffeattention_stream", ("*fp16",) * 4, activities)
    default = _autodiff._enzyme_pipeline(_autodiff._REVERSE_MODE)
    post = "enzyme-triton-opt"
    if options:
        post += "{function=revdiffeattention_stream" + options + "}"
    assert pipeline == default.replace("enzyme-triton-opt,lower-enzyme-triton",
                                       post + ",lower-enzyme-triton")


@pytest.mark.parametrize("case,custom", [("stream-rolled", False), ("stream-reload", True), ("stream-pre-ad", True)])
def test_native_optimization_controls(monkeypatch, case, custom):
    seen = []
    spec = SimpleNamespace(pass_pipeline="transform" if custom else None)
    monkeypatch.setattr(_autodiff, "_optimize_ttir", seen.append)
    monkeypatch.setattr(_autodiff, "_run_enzyme", lambda primal, spec: "derivative")
    monkeypatch.setattr(_autodiff, "_pipeline_cache_key", lambda spec: ("kernel", "hash"))
    with native_optimizations(case, "none"):
        control = _autodiff._pipeline_cache_key(spec)
        _autodiff._differentiate_ttir_module("primal", spec)
        assert seen == []
    with native_optimizations(case, "both"):
        both = _autodiff._pipeline_cache_key(spec)
        _autodiff._differentiate_ttir_module("primal", spec)
        assert seen == ["primal", "derivative"]
    assert both != control
    assert _autodiff._pipeline_cache_key(spec) == ("kernel", "hash")
    with native_optimizations(case, None):
        assert _autodiff._pipeline_cache_key(spec) == (control if case == "stream-pre-ad" else both)
