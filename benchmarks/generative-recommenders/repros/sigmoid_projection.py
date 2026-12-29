"""Check BF16 gate rounding before the HSTU caller can alter its activation."""

import argparse
from pathlib import Path
import sys

import torch

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=("ref", "vtc"))
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / f"generative-recommenders-{args.arm}"))
    from generative_recommenders.ops.triton.triton_hstu_linear import triton_layer_norm_mul_dropout_fwd
    from generative_recommenders.ops.pytorch.pt_hstu_linear import pytorch_norm_mul_dropout

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    def rand(*shape):
        return torch.empty(*shape, dtype=torch.bfloat16, device="cuda").uniform_(-0.1, 0.1)

    for cu, cx in ((False, False), (False, True), (True, False), (True, True)):
        torch.manual_seed(0)
        n, d = 1000, 512
        x, u, w, b = rand(n, d), rand(n, d), rand(d), rand(d)
        weight, residual = rand((1 + cu + cx) * d, 128), rand(n, 128)
        params = dict(
            eps=1e-6,
            dropout_ratio=0.0,
            training=False,
            concat_u=cu,
            concat_x=cx,
            mul_u_activation_type="sigmoid",
        )
        pt = pytorch_norm_mul_dropout(x, u, w, b, **params)
        y = triton_layer_norm_mul_dropout_fwd(x, u, w, b, seed=42, **params)[0]
        exact = torch.nn.functional.layer_norm(
            x.double(), (d,), w.double(), b.double(), 1e-6
        ) * torch.sigmoid(u.double())
        if cx:
            exact = torch.cat([x.double(), exact], 1)
        if cu:
            exact = torch.cat([u.double(), exact], 1)
        reference = residual.double() + exact @ weight.double()
        expected = torch.addmm(residual, pt, weight)
        print("concat U and X", cu, cx, "different activations", int((pt != y).sum()))
        for name, values in (("torch", pt), ("triton", y), ("fp64-rounded", exact.bfloat16())):
            result = torch.addmm(residual, values, weight)
            miss = ~torch.isclose(result, expected, atol=1e-5, rtol=0.016)
            print(
                name,
                "projection mismatches",
                int(miss.sum()),
                "relative L2 vs FP64",
                float((result.double() - reference).norm() / reference.norm()),
            )
            if name == "triton":
                for i in miss.any(1).nonzero().flatten().tolist():
                    for j in (y[i] != pt[i]).nonzero().flatten().tolist():
                        print(
                            "activation",
                            i,
                            j,
                            "PyTorch/Triton/FP64",
                            float(pt[i, j]),
                            float(y[i, j]),
                            float(exact[i, j]),
                        )
