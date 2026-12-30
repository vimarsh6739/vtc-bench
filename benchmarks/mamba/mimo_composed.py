"""Optional FP64 check of Mamba-3's Triton stages inside TileLang MIMO."""

import argparse
import itertools
import runpy
import sys
from pathlib import Path
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[2]
REFERENCES = ROOT / "mamba-ref/tests/ops/tilelang/test_mamba3_mimo.py"


def inputs(n16=False):
    """Same BF16 tensors and nonuniform output seed on both checkouts."""
    rng = torch.Generator().manual_seed(42)
    b, h, g, p = 1, 4, 1, 64
    t, r, n, chunk = (40, 4, 16, 8) if n16 else (48, 2, 64, 16)

    def rand(*dims):
        return torch.randn(dims, generator=rng)

    def bf(*dims):
        return rand(*dims).bfloat16()

    dt = torch.nn.functional.softplus(-3 + rand(b, h, t))
    x = {
        "Q": bf(b, t, r, g, n),
        "K": bf(b, t, r, g, n),
        "V": bf(b, t, h, p),
        "ADT": -dt * torch.rand(b, h, t, generator=rng),
        "DT": dt,
        "Trap": torch.rand(b, h, t, generator=rng).bfloat16(),
        "Q_bias": rand(h, r, n),
        "K_bias": rand(h, r, n),
        "MIMO_V": rand(h, r, p) / r,
        "MIMO_Z": rand(h, r, p),
        "MIMO_Out": rand(h, r, p) / r,
        "Angles": torch.rand(b, t, h, n // 4, generator=rng),
        "D": rand(h),
        "Z": bf(b, t, h, p),
    }
    return x, bf(b, t, h, p), chunk


def recurrence(step, x, bounds):
    """Use the frozen step reference, starting with a fresh state per sequence."""
    parts = []
    for a, b in itertools.pairwise(bounds):
        values = dict(x)
        for name in ("Q", "K", "V", "Angles", "Z"):
            values[name] = x[name][:, a:b]
        for name in ("DT", "ADT", "Trap"):
            values[name] = x[name][:, :, a:b]
        # The step reference rotates adjacent channels. MIMO's Triton/TileLang
        # pipeline rotates corresponding channels from the two halves. Apply
        # the same permutation to Q, K and both biases before rotary embedding.
        for name in ("Q", "K", "Q_bias", "K_bias"):
            values[name] = values[name].unflatten(-1, (2, -1)).transpose(-1, -2).flatten(-2)
        values["MIMO_O"] = values.pop("MIMO_Out")
        out, _ = step(**values)
        assert out.dtype == torch.float64
        parts.append(out)
    return torch.cat(parts, 1)


def expected(arm, packed):
    suffix = "_varlen" if packed else ""
    seg = "dacs_segsum_kernel" + suffix
    # The original caller recomputes the segment sums in backward.
    # The grouping and trapezoid kernels belong to the TileLang primal.
    common = [
        seg,
        "_reduce_grouped_qk_grads_and_bias_partial_kernel",
        "_finalize_qk_bias_kernel",
        "bwd_dtrap_ddt_kernel" + suffix,
    ]
    if arm == "vtc":
        return [*common, "revdiffe" + seg, "revdiffeangle_dt_fwd_kernel"]
    return [
        *common,
        "bwd_dadt_cumsum_fused_kernel" + suffix,
        "bwd_segsum_dadt_kernel" + suffix,
        "angle_dt_bwd_kernel",
    ]


def run(arm, step, packed, n16):
    from liger.measurement import check, fingerprint
    from mamba_ssm.ops.tilelang.mamba3.mamba3_mimo import mamba3_mimo
    from triton.compiler.compiler import CompiledKernel

    data, seed, chunk = inputs(n16)
    length = seed.shape[1]
    bounds = [0, 13, 31, length] if packed else [0, length]
    cu = torch.tensor(bounds, dtype=torch.int32, device="cuda") if packed else None
    leaves = {k: v.double().requires_grad_() for k, v in data.items()}
    target = recurrence(step, leaves, bounds)
    want = torch.autograd.grad(target, tuple(leaves.values()), seed.double())
    ref = {"out": target, **dict(zip(leaves, want, strict=True))}
    work = {k: v.cuda().requires_grad_() for k, v in data.items()}
    g = seed.cuda()
    held = [*work.values(), g] + ([cu] if packed else [])
    before = fingerprint(held)
    print(arm, bounds, "input and seed SHA256", before, flush=True)
    out = mamba3_mimo(**work, chunk_size=chunk, rotary_dim_divisor=4, dtype=torch.bfloat16, cu_seqlens=cu)
    assert fingerprint(held) == before
    held.extend([out, *(v for v in out.grad_fn.saved_tensors if v is not None)])
    frozen = fingerprint(held)

    def pull(cotangent):
        grads = torch.autograd.grad(out, tuple(work.values()), cotangent, retain_graph=True)
        assert fingerprint(held) == frozen
        return dict(zip(work, grads, strict=True))

    check({"out": out, **pull(g)}, ref, torch.bfloat16)
    assert all(x.count_nonzero() == 0 for x in pull(torch.zeros_like(g)).values())
    names = []
    meta = CompiledKernel.launch_metadata

    def observe(kernel, *args, **kwargs):
        names.append(kernel.name)
        return meta(kernel, *args, **kwargs)

    with patch.object(CompiledKernel, "launch_metadata", observe):
        actual = pull(g)
    if names != expected(arm, packed):
        raise AssertionError(f"Unexpected Triton launches {names}")
    print("Reverse step", names)
    errors = check({"out": out, **actual}, ref, torch.bfloat16)
    for name, err in errors.items():
        print(f"{name:10} relative L2 {err['l2']:.6g} peak {err['linf']:.6g}")
    print("FP64 output and all 14 gradients passed", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("ref", "vtc"))
    parser.add_argument(
        "--n16", action="store_true", help="reproduce the TileLang default warp layout failure"
    )
    args = parser.parse_args()
    sys.path[:0] = [str(ROOT / ("mamba-" + args.arm)), str(ROOT / "benchmarks")]
    step = runpy.run_path(str(REFERENCES))["mamba3_MIMO_step_ref"]
    for packed in (False, True):
        run(args.arm, step, packed, args.n16)


if __name__ == "__main__":
    main()
