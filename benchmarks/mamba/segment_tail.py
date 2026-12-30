"""Probe dense segment sums beyond the logical length without an invalid allocation."""

import argparse
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("ref", "vtc"))
    args = parser.parse_args()
    checkout = Path(__file__).resolve().parents[2] / ("mamba-" + args.arm)
    sys.path.insert(0, str(checkout))

    import torch
    from mamba_ssm.ops.triton.mamba3.mamba3_mimo_utils import compute_dacs_segsum_triton

    # The two inputs are identical up to length. Keep the five extra
    # elements allocated in both runs, so even the old load is safe.
    size, length = 32, 59
    x = -torch.arange(1, length + 1, dtype=torch.float64) / 128
    padded = torch.nn.functional.pad(x, (0, 2 * size - length)).reshape(2, size)
    prefix = padded.cumsum(-1)
    suffix = padded.sum(-1, keepdim=True) - prefix
    segments = (prefix[:, :, None] - prefix[:, None, :]).tril(-1)
    results = []
    for sentinel in (0.0, -0.25):
        storage = torch.nn.functional.pad(x.float(), (0, 2 * size - length), value=sentinel).cuda()
        before = storage.clone()
        da = storage[:length].view(1, 1, length)
        left, right, matrix = compute_dacs_segsum_triton(da, size)
        assert torch.equal(before, storage)
        # All quantities are exactly representable dyadic fractions.
        assert torch.equal(left.cpu().flatten(), prefix.flatten()[:length])
        assert torch.equal(right.cpu().flatten(), suffix.flatten()[:length])
        result = matrix.cpu().reshape(-1, size)
        assert torch.equal(result[:length], segments.reshape_as(result)[:length])
        results.append(result)
    clean, changed = results
    assert torch.equal(clean, segments.reshape_as(clean))
    error = (changed - clean).abs()
    print(args.arm, "all valid prefix, suffix and segment rows match FP64")
    print("Changed entries beyond the last token", error.count_nonzero().item(), "max", error.max().item())
    if error.count_nonzero():
        raise AssertionError("Dense segment output depends on memory outside the input view")


if __name__ == "__main__":
    main()
