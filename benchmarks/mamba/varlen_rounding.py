"""Reproduce the single disputed BF16 coordinate of test_chunk_state_varlen.

Recreate the upstream CUDA random stream, then evaluate one component on
the CPU. No Mamba kernel or VTC code is involved in these predictions.
"""

import torch
from torch.nn import functional as F


def inputs():
    torch.manual_seed(64 + 2)
    lengths = torch.randint(1, 200, (300,), device="cuda")
    length = int(lengths.sum())
    start, end = int(lengths[:70].sum()), int(lengths[:71].sum())
    b = torch.randn(length, 2, 32, dtype=torch.bfloat16, device="cuda") / 5
    x = torch.randn(length, 64, 64, dtype=torch.bfloat16, device="cuda")
    a = -0.1 * torch.rand(64, device="cuda")
    dt = F.softplus(torch.randn(length, 64, device="cuda") - 4)
    vals = (x[start:end, 46, 9], b[start:end, 1, 22], a[46], dt[start:end, 46])
    return start, tuple(v.cpu().double() for v in vals)


def predict(offset, x, b, a, dt, rounded):
    # Only the scaled B operand is rounded. All other operations use FP64.
    carry = 0.0
    while x.numel():
        size = min(64 - offset, x.numel())
        logs = a * dt[:size].cumsum(0)
        weighted = b[:size] * dt[:size] * (logs[-1] - logs).exp()
        if rounded:
            weighted = weighted.bfloat16().double()
        carry = carry * logs[-1].exp() + x[:size] @ weighted
        x, b, dt = x[size:], b[size:], dt[size:]
        offset = 0
    return carry


if __name__ == "__main__":
    start, values = inputs()
    x, b, a, dt = values
    logs = a * dt.cumsum(0)
    exact = (x * b * dt * (logs[-1] - logs).exp()).sum()
    print("FP64", exact.item())
    for mode, offset in (("packed", start % 64), ("individual", 0)):
        full = predict(offset, *values, rounded=False)
        torch.testing.assert_close(full, exact, rtol=1e-12, atol=1e-12)
        print(mode, predict(offset, *values, rounded=True).item())
