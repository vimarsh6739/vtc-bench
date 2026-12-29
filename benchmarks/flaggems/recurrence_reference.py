"""Exercise native recurrent schedules and the effect of implicit dot precision."""

import argparse
from pathlib import Path
import sys
import torch
import triton


def run(fg, h, half):
    torch.manual_seed(42)
    dtype = torch.float16 if half else torch.float32
    i = 7 if h < 16 else 19
    shapes = [(3, 4, i), (1, 4, h), (h, i), (h, h), (h,), (h,)]
    points = [
        (torch.randn(s, device="cuda") * 0.03).to(dtype).requires_grad_()
        for s in shapes
    ]
    leaves = [a.detach().cpu().double().requires_grad_() for a in points]
    args = (True, 1, 0.0, False, False, False)
    ys = fg.rnn_tanh(*points[:2], points[2:], *args)
    ref = torch._VF.rnn_tanh(*leaves[:2], leaves[2:], *args)
    seeds = [torch.randn_like(y) for y in ys]
    expected = torch.autograd.grad(ref, leaves, [s.cpu().double() for s in seeds])
    actual = torch.autograd.grad(ys, points, seeds)
    errors = [
        float((x.detach().cpu().double() - e.detach()).norm() / e.detach().norm())
        for x, e in zip((*ys, *actual), (*ref, *expected))
    ]
    print("Relative L2 for sequence, hidden, x, hx, W_i, W_h, b_i, b_h", errors)
    if triton.knobs.language.fp32_default == "ieee":
        assert max(errors) < (0.002 if half else 3.0e-6)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("ref", "vtc"))
    parser.add_argument("--width", type=int, default=9)
    parser.add_argument("--half", action="store_true")
    parser.add_argument("--ieee", action="store_true")
    options = parser.parse_args()
    if options.ieee:
        triton.knobs.language.fp32_default = "ieee"
    sys.path.insert(
        0,
        str(Path(__file__).resolve().parents[2] / ("flaggems-" + options.arm) / "src"),
    )
    import flag_gems

    run(flag_gems, options.width, options.half)
