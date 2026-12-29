"""Reproduce a persistent addmm cache collision with a fixed vector-bias winner."""

import argparse
from pathlib import Path
import sys

import torch
from triton.runtime.errors import OutOfResources

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from compat import ReferencePorts  # noqa: E402


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("upstream-key", "ref", "vtc"))
    mode = parser.parse_args().mode
    arm = "vtc" if mode == "vtc" else "ref"
    checkout = ROOT / f"generative-recommenders-{arm}"
    if arm == "ref":
        port = ReferencePorts(
            checkout, ROOT / "results/generative-recommenders/reference-ports", {"triton_addmm"}
        )
        sys.meta_path.insert(0, port)
    sys.path.insert(0, str(checkout))
    from generative_recommenders.ops.triton import triton_addmm as mm

    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    m, n, k = 131, 144, 80
    tuner = mm._addmm_fwd_tma_persistent
    # The reference still needs the one-subtile compatibility change.
    # Recreate only the four-field key in the original source.
    if mode == "upstream-key":
        tuner.keys = ["M", "N", "K", "WARP_SPECIALIZE"]
    winner = next(
        c
        for c in tuner.configs
        if (c.kwargs["BLOCK_M"], c.kwargs["BLOCK_N"], c.kwargs["BLOCK_K"]) == (64, 256, 32)
    )
    # This is a legal BF16 vector-bias winner on the validation GPU.
    first = dict(
        M=m,
        N=n,
        K=k,
        WARP_SPECIALIZE=False,
        BROADCAST_Y=True,
        DESCRIPTOR_DTYPES="torch.bfloat16,torch.bfloat16,torch.bfloat16",
    )
    tuner.cache[tuple(first[name] for name in tuner.keys)] = winner
    failures = 0
    for vector, dtype in [(True, torch.bfloat16), (False, torch.bfloat16), (True, torch.float32)]:
        x, w, b = [
            torch.randn(s, dtype=dtype, device="cuda") for s in ((m, k), (k, n), (n,) if vector else (m, n))
        ]
        print(mode, dtype, "vector" if vector else "matrix", flush=True)
        try:
            out = mm.triton_addmm_fwd_tma_persistent(x, w, b, warp_specialize=False)
        except OutOfResources as error:
            print(error, flush=True)
            failures += 1
            continue
        truth = x.double() @ w.double() + b.double()
        error = out.double() - truth
        rel = float(error.norm() / truth.norm())
        peak = float(error.abs().max() / truth.abs().max())
        print("relative L2", rel, "relative Linf", peak, flush=True)
        l2, linf = (1e-5, 3e-5) if dtype == torch.float32 else (0.008, 0.016)
        if not (rel <= l2 and peak <= linf):
            raise AssertionError("TMA result does not match FP64")
    print("keys", list(tuner.cache))
    if failures:
        raise SystemExit(1)
