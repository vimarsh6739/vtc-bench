"""Exercise the projection caller's gate selection with an identity matrix."""

import argparse
from pathlib import Path
import sys

import torch

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=("ref", "vtc"))
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / f"generative-recommenders-{args.arm}"))
    from generative_recommenders.ops.triton.triton_hstu_linear import triton_hstu_compute_output

    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    x, u = [torch.randn(41, 32, device="cuda", requires_grad=True) for _ in range(2)]
    w = torch.ones(32, device="cuda")
    b = torch.zeros_like(w)
    out = triton_hstu_compute_output(
        x,
        u,
        torch.zeros_like(x),
        w,
        b,
        torch.eye(32, device="cuda"),
        1e-6,
        0.0,
        False,
        mul_u_activation_type="silu",
        recompute_y_in_backward=True,
    )
    seed = torch.randn_like(out)
    grad = torch.autograd.grad(out, (x, u), seed)
    a, c = x.detach().double().requires_grad_(), u.detach().double().requires_grad_()
    norm = torch.nn.functional.layer_norm(a, (32,), eps=1e-6)
    for name, gate in (("raw", c), ("silu", torch.nn.functional.silu(c))):
        expected = norm * gate
        ref = torch.autograd.grad(expected, (a, c), seed.double(), retain_graph=True)

        def relative(y, t):
            return (y.detach().double() - t).norm().item() / t.norm().item()

        print(
            name,
            "relative L2 for output, dX, dU",
            *[relative(s, t) for s, t in zip((out, *grad), (expected, *ref), strict=True)],
        )
        if args.arm == "vtc" and name == "silu":
            torch.testing.assert_close(out.double(), expected, atol=2e-6, rtol=1e-5)
            torch.testing.assert_close(tuple(g.double() for g in grad), ref, atol=2e-6, rtol=1e-5)
