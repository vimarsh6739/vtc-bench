"""Explicit schedules replace VTC's default reverse pipeline."""

from unittest.mock import patch

import pytest
from vtc import _autodiff

from test_utils import reverse_transform_pipeline


@pytest.mark.parametrize("placement", ["none", "before", "after"])
def test_lower_tape_after_scheduling(placement):
    with patch("triton.runtime.cache.get_cache_manager") as manager:
        manager.return_value.get_file.return_value = "/tmp/schedule.mlir"
        passes = reverse_transform_pipeline("module {}", placement).split(",")

    default = _autodiff._DEFAULT_PIPELINES[_autodiff._REVERSE_MODE]
    assert ",".join(p for p in passes if not p.startswith("transform-")) == default
    assert passes[-3:] == ["enzyme-triton-opt", "lower-enzyme-triton", "canonicalize"]
    assert passes.count("enzyme-triton-opt") == 2
    if placement == "none":
        assert "transform-interpreter" not in passes
        manager.assert_not_called()
    else:
        transform = passes.index("transform-interpreter")
        reverse = passes.index("enzyme-wrap{...}")
        assert (transform < reverse) == (placement == "before")
        assert passes[transform + 1] == "enzyme-triton-opt"
