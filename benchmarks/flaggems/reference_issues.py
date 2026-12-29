"""Reproduce suspected library issues on the frozen checkout alone."""

import os
from pathlib import Path
import sys


def exact_nearest(fg, dim):
    import torch
    import torch.nn.functional as F

    # Resize a unique row of three pixels to five. Powers of two make every
    # possible subset of incoming gradient elements distinguishable.
    shape = (1, 1) + (1,) * (dim - 1) + (3,)
    size = (1,) * (dim - 1) + (5,)
    x = torch.arange(3.0, dtype=torch.float64).reshape(shape).requires_grad_()
    dy = torch.tensor([1.0, 2.0, 4.0, 8.0, 16.0], dtype=torch.float64).reshape(
        1, 1, *size
    )
    op = f"_upsample_nearest_exact{dim}d"
    primal = getattr(fg, op)(x.detach().float().cuda(), size)
    hand = getattr(fg, op + "_backward")(dy.float().cuda(), size, shape)
    print(op)
    print("FlagGems", primal.flatten().tolist(), hand.flatten().tolist())
    hits = []
    for mode in ("nearest", "nearest-exact"):
        y = F.interpolate(x, size=size, mode=mode)
        (dx,) = torch.autograd.grad(y, x, dy)
        print(mode, y.flatten().tolist(), dx.flatten().tolist())
        hits.append((torch.equal(y, primal.cpu()), torch.equal(dx, hand.cpu())))
    expected = [(True, dim == 2), (False, dim == 1)]
    if hits != expected:
        raise AssertionError(f"Unexpected agreement for (forward, backward): {hits}")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "flaggems-ref" / "src"))
    cache = Path(os.environ.get("FLAGGEMS_CACHE_DIR", Path.home() / ".flaggems"))
    os.environ["FLAGGEMS_CACHE_DIR"] = str(cache / "vtc-bench" / "ref")
    import flag_gems

    for dim in (1, 2):
        exact_nearest(flag_gems, dim)
