"""Reproduce a rightmost tie against masked padding in a partial reduction."""

import argparse
from importlib import import_module
from pathlib import Path
import sys


def check(arm):
    sys.path.insert(
        0, str(Path(__file__).resolve().parents[2] / ("flaggems-" + arm) / "src")
    )
    import torch

    errors = []
    for name, extreme in [("max", -torch.inf), ("min", torch.inf)]:
        module = import_module("flag_gems.ops.cum" + name)
        for abc in (False, True):
            entry = "part_" + name + ("_abc" if abc else "") + "_kernel"
            fn = getattr(module, entry)
            x = torch.full((239,), extreme, device="cuda")
            values = x.new_empty(2)
            idx = x.new_empty(2, dtype=torch.int64)
            params = (239, 1, 2) if abc else (239,)
            fn[(1, 2, 1) if abc else (2,)](x, None, values, idx, *params, 128, False)
            pieces = x.cpu().double().split(128)
            expected = [getattr(block, "cum" + name)(0) for block in pieces]
            order = [v.indices[-1].item() + 128 * i for i, v in enumerate(expected)]
            assert values.tolist() == [v.values[-1].item() for v in expected]
            print(entry, idx.tolist(), "expected", order)
            if idx.tolist() != order:
                errors.append(entry)
    if errors:
        raise AssertionError(f"Invalid partial positions in {errors}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("ref", "vtc"))
    check(parser.parse_args().arm)
