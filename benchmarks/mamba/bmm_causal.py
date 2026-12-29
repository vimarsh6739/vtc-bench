"""Check the causal BMM layout and both factor gradients without reading unwritten memory."""

import argparse
import os
import sys
from pathlib import Path
from unittest.mock import patch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("ref", "vtc"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    checkout = root / ("mamba-" + args.arm)
    sys.path[:0] = [str(checkout), str(root / "benchmarks")]
    os.environ["TRITON_F32_DEFAULT"] = "ieee"
    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"

    import torch
    from liger.measurement import check, fingerprint
    from mamba_ssm.ops.triton import ssd_bmm
    from triton.compiler.compiler import CompiledKernel

    torch.manual_seed(42)
    n = 256  # Larger than any of the upstream tiles.
    a, b = (torch.randn(1, n, 32) for _ in range(2))
    x, y = (z.double().requires_grad_() for z in (a, b))
    ref = (x @ y.transpose(1, 2)).unsqueeze(1)
    a, b = a.cuda(), b.cuda()
    initial = fingerprint((a, b))
    # Warm the original autotuner before observing one selected tile shape.
    ssd_bmm._bmm_chunk_fwd(a, b, n, causal=True)
    empty = torch.empty
    marked = []

    def sentinel(*args, **kwargs):
        out = empty(*args, **kwargs)
        if out.shape == ref.shape and out.is_cuda and out.dtype == torch.float32:
            out.fill_(float("nan"))
            marked.append(out)
        return out

    with patch.object(torch, "empty", sentinel):
        result = ssd_bmm._bmm_chunk_fwd(a, b, n, causal=True)
    assert len(marked) == 1 and result is marked[0]
    missing = result.isnan().cpu()
    assert missing[0, 0, 0, -1] and not missing.tril().any()
    print(f"{args.arm} skipped {int(missing.sum())} upper entries, including (0, {n - 1})")
    print("Valid triangle", check({"out": result.tril()}, {"out": ref.detach().tril()}, torch.float32))
    assert fingerprint((a, b)) == initial

    def backward(seed):
        if args.arm == "ref":
            return (ssd_bmm._bmm_chunk_bwd(b, seed.transpose(-1, -2)), ssd_bmm._bmm_chunk_bwd(a, seed))
        return ssd_bmm._bmm_chunk_vjp(a, b, seed, causal=True)

    target = ["_bmm_chunk_bwd_kernel"] * 2 if args.arm == "ref" else ["revdiffe_bmm_chunk_fwd_kernel"]
    seed = torch.randn(ref.shape).tril().cuda()
    original = fingerprint((a, b, seed, result))
    observe = CompiledKernel.launch_metadata
    names = []

    def record(kernel, *args, **kwargs):
        names.append(kernel.name)
        return observe(kernel, *args, **kwargs)

    for i, g in enumerate((seed, torch.zeros_like(seed), seed)):
        grads = torch.autograd.grad(ref.tril(), (x, y), g.cpu().double(), retain_graph=True)
        if i == 2:
            with patch.object(CompiledKernel, "launch_metadata", record):
                got = backward(g)
            assert names == target, names
        else:
            got = backward(g)
        if i == 1:
            assert all(not z.count_nonzero() for z in (*got, g))
        print(
            "VJP",
            i,
            check(
                dict(zip(("a", "b"), got, strict=True)),
                dict(zip(("a", "b"), grads, strict=True)),
                torch.float32,
            ),
        )
        assert fingerprint((a, b, seed, result)) == original
    print("Verified", names)


if __name__ == "__main__":
    main()
