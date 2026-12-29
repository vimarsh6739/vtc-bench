"""Check two training-time counter mismatches with deterministic Philox masks."""

import argparse
from pathlib import Path
import sys
from unittest.mock import patch

import torch

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=("ref", "vtc"))
    args = parser.parse_args()
    here = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(here), str(here.parents[1] / f"generative-recommenders-{args.arm}")]
    from dropout import inline_mask
    from fp8_cases import hstu_pullback
    from generative_recommenders.ops.triton import triton_fp8 as fp8, triton_hstu_linear as linear

    torch.manual_seed(42)
    n, d, block = 43, 93, 128
    seed, prob = (1 << 40) + 42, 0.375
    inputs = tuple(torch.randn(*shape, device="cuda") for shape in [(n, d), (n, d), (d,), (d,)])
    for fp, cu, cx in [(False, True, False), (False, False, True), (True, True, True)]:
        options = dict(
            eps=1.0e-6,
            dropout_ratio=prob,
            training=True,
            silu_u=False,
            concat_u=cu,
            concat_x=cx,
            mul_u_activation_type="none",
        )
        count = 1 + int(cu) + int(cx)
        keep = inline_mask(seed, n, d, count, prob, 3 * block, not fp, spacing=block).cuda()
        leaves = [t.double().requires_grad_() for t in inputs]
        x, u, w, b = leaves
        z = torch.nn.functional.layer_norm(x, (d,), w, b, 1.0e-6) * u
        parts = ([u] if cu else []) + ([x] if cx else []) + [z]
        oracle = torch.cat(parts, 1) * keep / (1 - prob)
        dy = torch.randn_like(oracle, dtype=torch.float32)
        gradients = torch.autograd.grad(oracle, leaves, dy.double())
        if fp:
            y, _, _, m, r, *launch = fp8.triton_hstu_output_fp8_quantize_fwd(
                *inputs, seed=seed, save_y=True, **options
            )
            *actual, replayed = hstu_pullback(args.arm == "vtc", dy, inputs, (m, r), launch, options, True)
        else:
            with (
                patch.object(linear, "is_sm100_plus", return_value=False),
                patch.object(linear, "COMPUTE_OUTPUT_LN_FAST_DROPOUT", True),
            ):
                y, m, r, block_size, warps, returned, _ = linear.triton_layer_norm_mul_dropout_fwd(
                    *inputs, seed=seed, **options
                )
                *actual, replayed = linear.triton_layer_norm_mul_dropout_bwd(
                    dy, *inputs, m, r, block_size, warps, seed=returned, compute_y=True, **options
                )
        torch.testing.assert_close(y.double(), oracle, atol=3.0e-6, rtol=1.0e-5)
        errors = [
            float((value.double() - ref).norm() / ref.norm())
            for value, ref in zip(actual, gradients, strict=True)
        ]
        print(
            "FP8, concat_u, concat_x",
            fp,
            cu,
            cx,
            "wrong replay mask entries",
            int(((replayed != 0) != keep).sum()),
            "gradient relative L2",
            errors,
        )
        if args.arm == "vtc":
            torch.testing.assert_close(replayed.double(), oracle, atol=3.0e-6, rtol=1.0e-5)
            assert max(errors) < 1.0e-5
