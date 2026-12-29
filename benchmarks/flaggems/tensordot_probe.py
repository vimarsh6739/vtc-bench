"""Isolate the frozen FP64 contraction from its automatic tile selection."""

from pathlib import Path
import sys

import torch
import vtc

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "flaggems-ref" / "src"))
from flag_gems.ops.tensordot import tensordot_mm_kernel


def run():
    torch.manual_seed(42)
    a = torch.randn(3, 20, dtype=torch.double, device="cuda")
    b = torch.randn(20, 6, dtype=torch.double, device="cuda")
    o = a.new_empty(3, 6)
    g = torch.randn_like(o)
    da, db = torch.zeros_like(a), torch.zeros_like(b)
    s = (3, 6, 20, *a.stride(), *b.stride(), *o.stride())
    m = dict(
        BLOCK_M=32, BLOCK_N=32, BLOCK_K=32, GROUP_M=8, IS_FP64=True, MANUAL_FP64=False
    )
    fn = tensordot_mm_kernel.jit_function
    p = fn[(1,)](a, b, o, *s, **m)
    print("FWD.shared", p.metadata.shared, flush=True)
    x = a.cpu().requires_grad_()
    y = b.cpu().requires_grad_()
    z = x @ y
    torch.testing.assert_close(o.cpu(), z, rtol=1e-11, atol=1e-11)
    rev = vtc.autodiff(fn, fast_math=True, zeroed_grad_args=("A", "B"))
    rev[(1,)](
        vtc.Duplicated(a, da),
        vtc.Duplicated(b, db),
        vtc.DuplicatedNoNeed.from_seed(g),
        *s,
        **m,
    )
    for got, ref in zip((da, db), torch.autograd.grad(z, (x, y), g.cpu())):
        torch.testing.assert_close(got.cpu(), ref, rtol=1e-11, atol=1e-11)
    print("PASS")


if __name__ == "__main__":
    run()
