"""Exercise the original attention launchers beyond 2**31 position elements on a 32 GiB GPU."""

import argparse
import sys
from pathlib import Path

import torch


def run(module, check, stride):
    # Only 13 rows per head are live. The stride fits signed i32, the product
    # of the last head index and stride in the large case does not.
    n, heads, d = 13, 3, 32
    scale = d**-0.5
    torch.manual_seed(42)
    q, k, v, seed = [torch.randn(n, heads, d) for _ in range(4)]
    term = torch.randn(n, heads, 2 * n - 1)
    variables = [x.double().requires_grad_() for x in (q, k, v, term)]
    a, b, c, p = variables
    offset = n - 1 + torch.arange(n)[None, :] - torch.arange(n)[:, None]
    logits = torch.einsum("ihd,jhd->ihj", a, b) * scale + p.gather(2, offset[:, None, :].expand(n, heads, n))
    ref = torch.einsum("ihj,jhd->ihd", logits.softmax(-1), c)
    grads = torch.autograd.grad(ref, variables, seed.double())
    keys = ["out", "lse", "dq", "dk", "dv", "d_term"]
    expected = dict(zip(keys, (ref.detach(), logits.detach().logsumexp(-1), *grads), strict=True))

    position, d_position = [
        torch.empty_strided(term.shape, (32, stride, 1), device="cuda", dtype=torch.float32) for _ in range(2)
    ]
    position.copy_(term)
    d_position.zero_()
    starts = torch.tensor([0], dtype=torch.int32, device="cuda")
    lengths = torch.tensor([n], dtype=torch.int32, device="cuda")
    rng = torch.tensor(7, dtype=torch.int64, device="cuda")
    incoming = seed.cuda()
    args = (q.cuda(), k.cuda(), v.cuda(), position, starts, lengths, n)
    out, lse = module._forward(*args, 0.0, rng, scale)
    dq, dk, dv = module._backward(*args, lse, incoming, 0.0, rng, scale, d_position)
    actual = dict(zip(keys, (out, lse, dq, dk, dv, d_position.contiguous()), strict=True))
    errors = check(actual, expected, "fp32")
    torch.testing.assert_close(incoming.cpu(), seed, rtol=0, atol=0)
    print(
        "last head starts at", (heads - 1) * stride, "max relative L2", max(e["l2"] for e in errors.values())
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=["ref", "vtc"])
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from benchmark import ROOT, select_checkout
    from measurement import check

    select_checkout(ROOT / f"nemo-{args.arm}")
    from nemo.collections.asr.parts.triton import rel_pos_attention

    run(rel_pos_attention, check, 2**15 + 32)
    if torch.cuda.mem_get_info()[0] < 18 * 1024**3:
        raise SystemExit("Need at least 18 GiB of free memory for two strided FP32 tensors")
    run(rel_pos_attention, check, 2**30 + 32)
