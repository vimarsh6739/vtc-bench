"""Diagnose strict FP64 agreement near the angle scan's 2π wrap."""

import argparse
import math
import os
import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

if __package__:
    from .cases import angle_case
else:
    from cases import angle_case


@triton.jit
def sample_tanh(x, y, n, fn: tl.constexpr):
    i = 256 * tl.program_id(0) + tl.arange(0, 256)
    value = tl.load(x + i, mask=i < n, other=0).to(tl.float32)
    tl.store(y + i, fn(value), mask=i < n)


def with_original_tanh(data):
    """Run just the PTX operation, then use FP64 for all remaining math."""
    from mamba_ssm.ops.triton.mamba3.utils import tanh_approx

    a = data["angle"]
    t = torch.empty_like(a, dtype=torch.float32)
    sample_tanh[(triton.cdiv(a.numel(), 256),)](a, t, a.numel(), tanh_approx)
    step = data["dt"].cpu().double().transpose(1, 2).unsqueeze(-1)
    start = data["init_state"].cpu().double().unsqueeze(1)
    return ((t.cpu().double() * math.pi * step).cumsum(1) + start).remainder(2 * math.pi)


def probe(arm, dtype, seed):
    """Check the raw scalar values, circular error and every pullback independently."""
    from liger.measurement import check, fingerprint

    torch.manual_seed(seed)
    b, t, h, n = 1, 2345, 8, 32
    case = angle_case(
        {
            "angle": torch.randn(b, t, h, n).to(dtype),
            "dt": 0.001 * 100.0 ** torch.rand(b, h, t),
            "init_state": torch.randn(b, h, n),
        },
        final=True,
    )
    data = {k: x.cuda() for k, x in case.inputs.items()}
    inputs = {k: x.double().requires_grad_() for k, x in case.inputs.items()}
    before = fingerprint(data.values())
    ys, saved = case.forward(**data)
    expected = case.oracle(**inputs)
    rng = torch.Generator().manual_seed(seed + 1)
    seeds = tuple(torch.randn(y.shape, generator=rng).to(y.dtype).cuda() for y in ys)
    refs = torch.autograd.grad(expected, tuple(inputs.values()), tuple(g.cpu().double() for g in seeds))
    immutable = [*data.values(), *ys, *seeds]
    frozen = fingerprint(immutable)
    print(arm, dtype, "seed", seed, "fingerprint", fingerprint([*data.values(), *seeds]))
    failed = []
    for key, got, ref in zip(("angle", "terminal"), ys, expected, strict=True):
        x = got.cpu().double()
        ref = ref.detach()
        diff = x - ref
        wrap = diff.abs() > math.pi
        arc = (diff + math.pi).remainder(2 * math.pi) - math.pi
        print(
            key,
            "raw L2",
            float(diff.norm() / ref.norm()),
            "raw peak",
            float(diff.abs().max() / ref.abs().max()),
        )
        print("different turns", int(wrap.sum()), "/", wrap.numel(), "max arc", float(arc.abs().max()))
        if wrap.any():
            index = tuple(wrap.nonzero()[0].tolist())
            print("index", index, "kernel", float(x[index]), "FP64", float(ref[index]))
            if key == "angle":
                approx = with_original_tanh(data)
                print(
                    "PTX tanh then FP64",
                    float(approx[index]),
                    "different turns",
                    int(((x - approx).abs() > math.pi).sum()),
                )
        # Circular distance is diagnostic. Do not treat a different raw output as a pass.
        try:
            check({key: x}, {key: ref}, dtype)
        except AssertionError as exc:
            failed.append(str(exc))
        check({key: ref + arc}, {key: ref}, dtype)
    for i in range(3):
        cotangents = tuple(torch.zeros_like(g) for g in seeds) if i == 1 else seeds
        grads = case.backward(data, ys, saved, cotangents)
        if i == 1:
            assert all(not dx.count_nonzero() for dx in grads)
        else:
            errors = check(dict(zip(inputs, grads, strict=True)), dict(zip(inputs, refs, strict=True)), dtype)
            if i == 0:
                print("gradient errors", errors)
        assert before == fingerprint(data.values()) and frozen == fingerprint(immutable)
    print("Gradient and mutation checks passed")
    return failed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=["ref", "vtc"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(root / ("mamba-" + args.arm)), str(root / "benchmarks")]
    os.environ["TRITON_F32_DEFAULT"] = "ieee"
    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    failures = []
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        for error in probe(args.arm, dtype, args.seed):
            failures.append(f"{dtype} {error}")
    if failures:
        raise SystemExit("\n".join(failures))


if __name__ == "__main__":
    main()
