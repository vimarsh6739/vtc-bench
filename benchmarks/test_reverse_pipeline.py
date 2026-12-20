"""Explicit schedules replace VTC's default reverse pipeline."""

from unittest.mock import patch

import pytest

from test_utils import reverse_transform_pipeline


@pytest.mark.parametrize("placement", ["none", "before", "after"])
def test_lower_tape_after_scheduling(placement):
    with patch("triton.runtime.cache.get_cache_manager") as manager:
        manager.return_value.get_file.return_value = "/tmp/schedule.mlir"
        passes = reverse_transform_pipeline("module {}", placement).split(",")

    assert passes[-2:] == ["lower-enzyme-triton", "canonicalize"]
    assert passes.count("lower-enzyme-triton") == 1
    if placement == "none":
        assert "transform-interpreter" not in passes
        manager.assert_not_called()
    else:
        transform = passes.index("transform-interpreter")
        reverse = passes.index("enzyme-wrap{...}")
        assert (transform < reverse) == (placement == "before")
