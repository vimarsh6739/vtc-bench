"""Inspect how splitting a 128-column sum affects the seed for a BF16 gate."""

from pathlib import Path
import sys

import torch

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "generative-recommenders-vtc"))
    from generative_recommenders.ops.triton import triton_addmm as mm

    torch.backends.cuda.matmul.allow_tf32 = False

    def rand(*shape):
        return torch.empty(*shape, dtype=torch.bfloat16, device="cuda").uniform_(-0.1, 0.1)

    for group, row, col in ((True, 972, 265), (False, 845, 464)):
        # Recreate the upstream training test's weight and output cotangent.
        torch.manual_seed(0)
        n, d, width = 1000, 512, 128
        params = 4 if group else d
        rand(n, d)
        rand(n, d)
        rand(params)
        rand(params)
        w = rand(3 * d, width)
        residual = rand(n, width)
        seed = torch.randn_like(residual) * 0.1

        # For fixed W and residual the pullback for Y is independent of Y.
        y = w.new_zeros((n, 3 * d)).requires_grad_()
        (ref,) = torch.autograd.grad(torch.addmm(residual, y, w), y, seed)
        oracle = y.detach().double().requires_grad_()
        (exact,) = torch.autograd.grad(residual.double() + oracle @ w.double(), oracle, seed.double())
        print("GroupNorm" if group else "LayerNorm", row, col, float(ref[row, col]), float(exact[row, col]))
        active = (True, False, True)
        for block in (64, 128):
            got, _, _ = mm._launch_addmm_vjp(
                mm._addmm_vjp(active),
                y.detach(),
                w,
                residual,
                seed,
                False,
                False,
                active=active,
                block_n=block,
            )
            print(
                "columns per program",
                block,
                "seed",
                float(got[row, col]),
                "different BF16 values",
                int((got != ref).sum()),
                "relative L2 vs FP64",
                float((got.double() - exact).norm() / exact.norm()),
            )
