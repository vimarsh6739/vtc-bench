"""Compare public masked attention to CPU FP64 SDPA, including all three input gradients."""

import argparse
from pathlib import Path
import sys
import torch


def run(fg, kind, check, wide=False):
    torch.manual_seed(42)

    def tensor(rows):
        return (
            torch.randn(
                1,
                2,
                rows,
                48 if wide else 32,
                device="cuda",
                dtype=torch.float32 if wide else torch.float16,
            )
            * 0.25
        ).requires_grad_()

    qkv = [tensor(n) for n in (33, 37, 37)]
    cpu = [v.detach().cpu().double().requires_grad_() for v in qkv]
    bias = None
    if kind == "bool":
        bias = torch.rand(33, 37, device="cuda") > 0.25
        bias[0] = False
    if kind == "additive":
        bias = torch.randn(33, 37, dtype=torch.float16, device="cuda") * 0.5
    mask = (
        None
        if bias is None
        else (bias.cpu() if kind == "bool" else bias.cpu().double())
    )
    y = fg.scaled_dot_product_attention(*qkv, attn_mask=bias)
    ref = torch.nn.functional.scaled_dot_product_attention(*cpu, attn_mask=mask)
    g = torch.randn_like(y)
    gradients = torch.autograd.grad(y, qkv, g)
    expected = torch.autograd.grad(ref, cpu, g.cpu().double())
    errors = []
    for point, oracle in zip((y, *gradients), (ref, *expected)):
        z = point.detach().cpu().double()
        errors.append(float((z - oracle.detach()).norm() / oracle.detach().norm()))
    print(kind, "relative L2 of output, dQ, dK and dV", errors, flush=True)
    if check or kind == "unmasked":
        assert all(e < (3e-6 if wide else 0.002) for e in errors)


def scales(fg, check):
    torch.manual_seed(255)
    q, k, v = [
        torch.randn(1, 2, m, 32).double().requires_grad_() * 0.25 for m in (33, 37, 37)
    ]
    pad = torch.ones(33, 37, dtype=torch.bool).triu(1)
    for scale in (0.0, -0.125, 0.125):
        expected = ((q @ k.transpose(-1, -2)) * scale).masked_fill(
            pad, -float("inf")
        ).softmax(-1) @ v
        cpu = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, is_causal=True, scale=scale
        )
        gpu = fg.scaled_dot_product_attention(
            *(x.detach().float().cuda() for x in (q, k, v)), is_causal=True, scale=scale
        )
        print(
            "scale",
            scale,
            "max absolute error CPU SDPA, FlagGems",
            float((cpu - expected).detach().abs().max()),
            float((gpu.double().cpu() - expected.detach()).abs().max()),
        )
        if check:
            torch.testing.assert_close(
                gpu.cpu().double(), expected, rtol=1.0e-5, atol=1.0e-6
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=["ref", "vtc"])
    parser.add_argument("--scales", action="store_true")
    parser.add_argument("--wide", action="store_true")
    opts = parser.parse_args()
    sys.path.insert(
        0, str(Path(__file__).resolve().parents[2] / ("flaggems-" + opts.arm) / "src")
    )
    import flag_gems

    if opts.wide:
        run(flag_gems, "unmasked", opts.arm == "vtc", True)
    elif opts.scales:
        scales(flag_gems, opts.arm == "vtc")
    else:
        for mode in ("unmasked", "additive", "bool"):
            run(flag_gems, mode, opts.arm == "vtc")
