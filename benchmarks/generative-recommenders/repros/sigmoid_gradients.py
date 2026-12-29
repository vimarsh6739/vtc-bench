"""Check all sigmoid projection gradients even where the upstream forward assertion stops."""

import itertools
from pathlib import Path
import sys

import torch


def check(cu, cx, replay):
    torch.manual_seed(0)
    n, d, width = 1000, 512, 128

    def rand(*shape):
        return torch.empty(*shape, dtype=torch.bfloat16, device="cuda").uniform_(-0.1, 0.1).requires_grad_()

    inputs = dict(
        attn=rand(n, d),
        u=rand(n, d),
        norm_weight=rand(d),
        norm_bias=rand(d),
        output_weight=rand(d * (1 + cu + cx), width),
        x=rand(n, width),
    )
    options = dict(
        norm_eps=1e-6,
        dropout_ratio=0.0,
        training=False,
        concat_u=cu,
        concat_x=cx,
        mul_u_activation_type="sigmoid",
        group_norm=False,
        num_heads=4,
        linear_dim=d // 4,
        recompute_y_in_backward=replay,
    )
    snapshot = [v.detach().clone() for v in inputs.values()]
    pt = hstu_compute_output(**inputs, **options, kernel=HammerKernel.PYTORCH)
    dy = torch.randn_like(pt) * 0.1
    original_seed = dy.clone()
    pt_grads = torch.autograd.grad(pt, tuple(inputs.values()), dy)
    vtc = hstu_compute_output(**inputs, **options, kernel=HammerKernel.TRITON)
    vtc_grads = torch.autograd.grad(vtc, tuple(inputs.values()), dy)
    torch.testing.assert_close(dy, original_seed, atol=0, rtol=0)
    torch.testing.assert_close(list(inputs.values()), snapshot, atol=0, rtol=0)

    # Derive a separate CPU FP64 oracle from the exact BF16 inputs and cotangent.
    args = [v.cpu().double().requires_grad_() for v in snapshot]
    a, u, w, b, weight, x = args
    gated = torch.nn.functional.layer_norm(a, (d,), w, b, eps=1e-6) * torch.sigmoid(u)
    pieces = ([u] if cu else []) + ([a] if cx else []) + [gated]
    oracle = x + torch.cat(pieces, 1) @ weight
    grads = torch.autograd.grad(oracle, args, original_seed.cpu().double())
    expected = dict(y=oracle, **dict(zip(inputs, grads, strict=True)))
    print(f"concat_u={cu} concat_x={cx} replay={replay}", flush=True)
    for name, y, gs in (("torch", pt, pt_grads), ("vtc", vtc, vtc_grads)):
        actual = dict(y=y, **dict(zip(inputs, gs, strict=True)))
        errors = compare(actual, expected, exact=False)
        print(name, "L2", {k: f"{e['l2']:.5g}" for k, e in errors.items()}, flush=True)
        print(name, "Linf", {k: f"{e['linf']:.5g}" for k, e in errors.items()}, flush=True)

    # Isolate projection rounding by supplying the *same* rounded gate
    # to PyTorch addmm and differentiating that product with autograd.
    with torch.no_grad():
        gate = triton_layer_norm_mul_dropout_fwd(
            inputs["attn"],
            inputs["u"],
            inputs["norm_weight"],
            inputs["norm_bias"],
            eps=1e-6,
            dropout_ratio=0.0,
            training=False,
            seed=42,
            concat_u=cu,
            concat_x=cx,
            mul_u_activation_type="sigmoid",
        )[0]
    controlled = torch.addmm(inputs["x"], gate, inputs["output_weight"])
    (controlled_grad,) = torch.autograd.grad(controlled, inputs["output_weight"], original_seed)
    torch.testing.assert_close(vtc, controlled)
    torch.testing.assert_close(vtc_grads[4], controlled_grad)
    print(
        "same-gate BF16 differences",
        "output",
        int((controlled != vtc).sum()),
        "weight gradient",
        int((controlled_grad != vtc_grads[4]).sum()),
        flush=True,
    )

    # Keep the original elementwise assertion separate from the FP64 checks.
    for name, a, b in zip(("y", *inputs), (pt, *pt_grads), (vtc, *vtc_grads), strict=True):
        try:
            torch.testing.assert_close(a, b)
        except AssertionError as exc:
            print("upstream disagreement", name, exc, flush=True)


if __name__ == "__main__":
    here = Path(__file__).resolve()
    sys.path[:0] = [str(here.parents[1]), str(here.parents[3] / "generative-recommenders-vtc")]
    from generative_recommenders.common import HammerKernel
    from generative_recommenders.ops.hstu_compute import hstu_compute_output
    from generative_recommenders.ops.triton.triton_hstu_linear import triton_layer_norm_mul_dropout_fwd
    from measurement import compare

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    for options in itertools.product((False, True), repeat=3):
        check(*options)
