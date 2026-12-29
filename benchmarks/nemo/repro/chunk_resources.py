"""Check NeMo's first FP32 chunked projection tile and report its reverse resources."""

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark import ROOT, make_case, select_checkout
from measurement import evaluate

if __name__ == "__main__":
    select_checkout(ROOT / "nemo-vtc")
    torch.manual_seed(42)
    case = make_case("rnnt-joint", "chunked", autotune=True)
    for tuner in case.tuners.values():
        tuner.configs = tuner.configs[:1]
    with case.settings(), torch.cuda.stream(torch.cuda.Stream()):
        result = evaluate(case, True, 42, ())
    [launch] = result["launches"]["backward"]
    print(json.dumps({"backward": launch, "errors": result["errors"]}, indent=2))
