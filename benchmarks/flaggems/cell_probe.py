"""Check which hidden columns the frozen LSTM writes, including its workspace."""

from pathlib import Path
import sys
import torch


def check(width):
    from flag_gems.ops._thnn_fused_lstm_cell import _thnn_fused_lstm_cell_kernel

    gates = torch.zeros((2, 4 * width), device="cuda")
    other = torch.zeros_like(gates)
    x = torch.zeros((2, width), device="cuda")
    h = torch.full_like(x, torch.nan)
    c = torch.full_like(x, torch.nan)
    w = torch.full_like(gates, torch.nan)
    _thnn_fused_lstm_cell_kernel[(2,)](
        gates, other, x, gates, other, h, c, w, 2, width, False, False, 128, num_warps=4
    )
    # For zero logits all cell and hidden states vanish. The gates
    # contain three sigmoids of zero and a tanh of zero.
    sigmoid = torch.full_like(x, 0.5)
    ref = torch.cat([sigmoid, sigmoid, x, sigmoid], 1)
    for name, value, gold in zip(("h", "c", "workspace"), (h, c, w), (x, x, ref)):
        missing = value.isnan().sum().item()
        print(width, name, "unwritten", missing)
        assert missing == 2 * max(0, width - 128) * (4 if name == "workspace" else 1)
        valid = value.isfinite()
        torch.testing.assert_close(value[valid], gold[valid])


if __name__ == "__main__":
    sys.path.insert(
        0, str(Path(__file__).resolve().parents[2] / "flaggems-ref" / "src")
    )
    check(128)
    check(149)
