"""The attention ablations must change only the requested post-AD options."""

import pytest

from attention_vjp import STREAM_OPT, attention_stream
from vtc import _autodiff, autodiff


@pytest.mark.parametrize("case,options", [
    ("stream-control", ""),
    ("stream-reload", " readonly-args=2,4"),
    ("stream-fp16-dot", " allow-fp16-dot=true"),
    ("stream-reload-fp16-dot", " readonly-args=2,4 allow-fp16-dot=true"),
])
def test_stream_pipeline(case, options):
    diff = autodiff(attention_stream, **STREAM_OPT[case])
    assert diff._pass_pipeline is None
    runtime = ("Q", "K", "V", "O")
    activities = ("enzyme_dup",) * 4
    spec = _autodiff._DiffSpec(diff._mode, runtime, activities, runtime, "test", None, False, opt=diff._opt)
    pipeline = spec.pipeline("revdiffeattention_stream", ("*fp16",) * 4, activities)
    default = _autodiff._DEFAULT_PIPELINES[_autodiff._REVERSE_MODE]
    post = "enzyme-triton-opt"
    if options:
        post += "{function=revdiffeattention_stream" + options + "}"
    assert pipeline == default.replace("enzyme-triton-opt,lower-enzyme-triton",
                                       post + ",lower-enzyme-triton")


def test_native_optimization_controls(monkeypatch):
    from test_utils import pass_placement

    seen = []
    monkeypatch.setattr(_autodiff, "_optimize_ttir", lambda module: seen.append(module))
    monkeypatch.setattr(_autodiff, "_run_enzyme", lambda primal, spec: "derivative")
    monkeypatch.setattr(_autodiff, "_pipeline_cache_key", lambda spec: ("kernel", "hash"))
    with pass_placement("none"):
        control = _autodiff._pipeline_cache_key(None)
        _autodiff._differentiate_ttir_module("primal", None)
        assert seen == []
    with pass_placement("both"):
        assert _autodiff._pipeline_cache_key(None) != control
        _autodiff._differentiate_ttir_module("primal", None)
        assert seen == ["primal", "derivative"]
    assert _autodiff._pipeline_cache_key(None) == ("kernel", "hash")
