"""Standalone reproducer for two missed optimizations. No EquiTriton imports."""

import torch
import triton
import triton.language as tl
import vtc


@triton.jit
def packed(x, out, N: tl.constexpr, BLOCK: tl.constexpr, CONSTANT: tl.constexpr):
    pid = tl.program_id(0)
    i = tl.arange(0, BLOCK) + BLOCK * pid
    a = tl.load(x + i, mask=i < N, other=0.0)
    j = tl.arange(0, BLOCK) * 3 + 3 * BLOCK * pid
    if CONSTANT:
        tl.store(out + j, 1.0, mask=j < N * 3)
    else:
        tl.store(out + j, a, mask=j < N * 3)
    tl.store(out + j + 1, a * a, mask=j + 1 < N * 3)
    tl.store(out + j + 2, a + a, mask=j + 2 < N * 3)


def main():
    n = 131
    vjp = vtc.autodiff(packed, fast_math=True, zeroed_grad_args=("x",))
    for dtype in (torch.float32, torch.float64):
        x = torch.linspace(-1, 1, n, dtype=dtype, device="cuda")
        dy = torch.linspace(-0.5, 0.8, n * 3, dtype=dtype, device="cuda").view(n, 3)
        for constant in (False, True):
            grad, original = torch.zeros_like(x), dy.clone()
            kernel = vjp[(n,)](vtc.Duplicated(x, grad), vtc.DuplicatedNoNeed.from_seed(dy), n, 64, constant)
            t = x.clone().requires_grad_()
            y = torch.stack([torch.ones_like(t) if constant else t, t * t, t + t], 1)
            torch.testing.assert_close(grad, torch.autograd.grad(y, t, dy)[0])
            assert torch.equal(dy, original)
            ttir = kernel.asm["ttir"]
            print(
                dtype,
                f"{constant=}",
                f"readonly={kernel.metadata.vtc_readonly_seeds}",
                f"clears={ttir.count('enzyme.dead_seed_clear')}",
                f"atomics={ttir.count('tt.atomic_rmw')}",
            )


if __name__ == "__main__":
    main()
