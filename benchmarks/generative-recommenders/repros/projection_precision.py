"""Track one BF16 projection weight through upstream, Triton and FP64 math."""

import argparse
from pathlib import Path
import sys

import torch

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=("ref", "vtc"))
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / f"generative-recommenders-{args.arm}"))
    from generative_recommenders.ops.triton import triton_hstu_linear as ops
    from generative_recommenders.ops.pytorch.pt_hstu_linear import pytorch_norm_mul_dropout

    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    def rand(*shape):
        return torch.empty(*shape, dtype=torch.bfloat16, device="cuda").uniform_(-0.1, 0.1)

    n, h, d = 1000, 4, 128
    x, u = rand(n, h * d), rand(n, h * d)
    w, b = rand(h), rand(h)
    output = rand(h * d, d)
    residual = rand(n, d)
    seed = torch.randn_like(residual) * 0.1
    params = dict(eps=1e-6, dropout_ratio=0.0, training=False, num_heads=h, linear_dim=d)
    baseline = pytorch_norm_mul_dropout(x, u, w, b, group_norm=True, **params)
    y, m, r, bd, bh, nw, returned = ops.triton_group_norm_mul_dropout_fwd(x, u, w, b, seed=42, **params)
    *_, reconstructed = ops.triton_group_norm_mul_dropout_bwd(
        seed @ output.T, x, u, w, b, m, r, bd, bh, nw, seed=returned, compute_y=True, **params
    )
    value = (
        torch.nn.functional.group_norm(x.double().view(n, h, d), h, w.double(), b.double(), 1e-6).reshape(
            n, -1
        )
        * u.double()
    )
    oracle = output.double().requires_grad_()
    (expected,) = torch.autograd.grad(residual.double() + value @ oracle, oracle, seed.double())
    results = {}
    for name, t in [
        ("torch", baseline),
        ("triton", y),
        ("replayed", reconstructed),
        ("fp64-rounded", value.bfloat16()),
    ]:
        dw = t.T @ seed
        results[name] = dw
        print(
            name,
            "rounded activations different from PyTorch",
            int((t != baseline).sum()),
            "dW[241,67]",
            float(dw[241, 67]),
            "relative L2 vs FP64",
            float((dw.double() - expected).norm() / expected.norm()),
        )
    print("fp64 dW[241,67]", float(expected[241, 67]))
    print(
        "mismatches at upstream tolerances",
        int((~torch.isclose(results["torch"], results["replayed"], atol=1e-5, rtol=0.016)).sum()),
    )
    for i in (baseline[:, 241] != y[:, 241]).nonzero().flatten().tolist():
        print(
            "row",
            i,
            "PyTorch/Triton/FP64",
            float(baseline[i, 241]),
            float(y[i, 241]),
            float(value[i, 241]),
            "seed",
            float(seed[i, 67]),
        )
