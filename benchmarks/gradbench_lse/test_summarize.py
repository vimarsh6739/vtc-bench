"""A successful GradBench process can still leave an unusable transcript."""

import json
import math

import pytest

from summarize import summarize


def evaluation(request_id, function, size=1):
    output = math.log(size) if function == "primal" else [1 / size] * size
    return [
        {"message": {"kind": "evaluate", "id": request_id, "function": function, "input": {"x": [0.] * size}}},
        {"response": {"id": request_id, "success": True, "output": output,
                      "timings": [{"name": "evaluate", "nanoseconds": 10}]}},
        {"message": {"kind": "analysis", "of": request_id, "valid": True}},
    ]


def test_matching_evaluations():
    events = evaluation(1, "primal") + evaluation(2, "gradient")
    rows = list(summarize(map(json.dumps, events)))
    assert [row[:3] for row in rows] == [(1, "primal", True), (1, "gradient", True)]


@pytest.mark.parametrize("events", [
    [],
    evaluation(1, "primal"),
    evaluation(1, "primal") + evaluation(2, "gradient")[:-1],
    evaluation(1, "primal") + evaluation(2, "gradient", size=2),
    evaluation(1, "primal") + evaluation(2, "gradient") + evaluation(3, "primal"),
])
def test_incomplete_transcript(events):
    with pytest.raises(ValueError, match="did not validate|incomplete"):
        list(summarize(map(json.dumps, events)))


def test_rejected_gradient():
    events = evaluation(1, "primal") + evaluation(2, "gradient")
    events[-1]["message"]["valid"] = False
    with pytest.raises(ValueError, match="GradBench rejected"):
        list(summarize(map(json.dumps, events)))
