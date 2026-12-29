"""Reproduce the native and FlagGems fractional pooling sample orders."""

from pathlib import Path
import os
import sys


def check(fg, d):
    import torch
    import torch.nn.functional as F

    size = (5,) * d
    shape = (1, 1) + (9,) * d
    x = torch.arange(9**d, dtype=torch.float64).reshape(shape)
    samples = torch.tensor(
        [0.125, 0.5] if d == 2 else [0.125, 0.625, 0.5], dtype=torch.float64
    ).reshape(1, 1, d)
    name = f"fractional_max_pool{d}d"
    y, i = getattr(fg, name)(
        x.float().cuda(),
        3,
        output_size=size,
        return_indices=True,
        _random_samples=samples.float().cuda(),
    )
    for reverse in (False, True):
        order = samples.flip(-1) if reverse else samples
        ref, idx = getattr(F, name)(
            x, 3, output_size=size, return_indices=True, _random_samples=order
        )
        print(
            name, "reversed", reverse, "index mismatches", (idx != i.cpu()).sum().item()
        )
        expected = reverse == (d == 2)
        assert torch.equal(i.cpu(), idx) == expected
        assert torch.equal(y.cpu().double(), ref) == expected


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "flaggems-ref" / "src"))
    cache = Path(os.environ.get("FLAGGEMS_CACHE_DIR", Path.home() / ".flaggems"))
    os.environ["FLAGGEMS_CACHE_DIR"] = str(cache / "flaggems-ref")
    import flag_gems

    for d in (2, 3):
        check(flag_gems, d)
