"""Reproduce the original causal tile error or packed block pointer failure."""

import argparse
from pathlib import Path
import sys
import torch
import triton


def test(arm, packed):
    sys.path.insert(
        0, str(Path(__file__).resolve().parents[2] / ("flaggems-" + arm) / "src")
    )
    from flag_gems.ops.flash_kernel import flash_fwd_kernel, is_even_mn

    torch.manual_seed(42)
    if packed:
        from flag_gems.ops.flash_api import mha_varlan_fwd

        q, k, v = [
            torch.randn(33, 2, 32, device="cuda").half() * 0.25 for _ in range(3)
        ]
        lengths = torch.tensor([0, 33], dtype=torch.int32, device="cuda")
        y, *_ = mha_varlan_fwd(
            q,
            k,
            v,
            None,
            lengths,
            lengths,
            None,
            None,
            None,
            None,
            33,
            33,
            0.0,
            32**-0.5,
            False,
            False,
            -1,
            -1,
            0.0,
            False,
            None,
        )
        a, b, c = [t.cpu().double().transpose(0, 1) for t in (q, k, v)]
        expected = ((a @ b.transpose(1, 2) * 32**-0.5).softmax(-1) @ c).transpose(0, 1)
        error = float((y.cpu().double() - expected).norm() / expected.norm())
        print(arm, "packed relative L2", error)
        assert error < 0.002
        return
    m = n = 65
    d, h, hk, causal, bm, bn = 32, 2, 1, True, 32, 16
    b = 1

    def new(n, h):
        return (torch.randn(b, n, h, d, device="cuda") * 0.25).half()

    q, k, v = new(m, h), new(n, hk), new(n, hk)
    o = torch.empty_like(q)
    lse = torch.empty((b, h, m), device="cuda", dtype=torch.float32)
    scale = d ** (-0.5)
    ctx = (
        q.stride(1),
        k.stride(1),
        v.stride(1),
        q.stride(2),
        k.stride(2),
        v.stride(2),
        o.stride(1),
        o.stride(2),
        q.stride(0),
        k.stride(0),
        v.stride(0),
        o.stride(0),
        False,
        None,
        False,
        None,
        False,
        None,
        b,
        0,
        h,
        hk,
        h // hk,
        m,
        n,
        triton.cdiv(m, 128) * 128,
        triton.cdiv(n, 32) * 32,
        d,
        d,
        False,
        0.0,
        scale,
        scale * 1.4426950408889634,
        False,
        1.0,
        1.0,
        255,
        None,
        False,
        bool(causal),
        False,
        -1,
        0 if causal else -1,
        False,
        False,
        False,
        None,
        0,
        0,
        None,
        0,
        0,
        0,
    )
    meta = dict(
        IS_EVEN_MN=is_even_mn(m, n, bm, bn, -1, 0 if causal else -1),
        PRE_LOAD_V=False,
        BLOCK_M=bm,
        BLOCK_N=bn,
        BLOCK_K=triton.next_power_of_2(d),
        num_warps=4,
        num_stages=1,
    )
    kernel = flash_fwd_kernel.jit_function
    grid = (triton.cdiv(m, bm), b * h)
    kernel[grid](q, k, v, o, None, lse, *ctx, **meta)
    q0, k0, v0 = [x.cpu().double() for x in (q, k, v)]
    s = (
        q0.transpose(1, 2)
        @ k0.repeat_interleave(h // hk, dim=2).transpose(1, 2).transpose(2, 3)
    ) * scale
    if causal:
        s = s.masked_fill(
            torch.ones(m, n, dtype=torch.bool).triu(1 + n - m), -float("inf")
        )
    ref = (
        s.softmax(-1) @ v0.repeat_interleave(h // hk, dim=2).transpose(1, 2)
    ).transpose(1, 2)

    errors = [
        float((a.cpu().double() - r).norm() / r.norm())
        for a, r in zip((o, lse), (ref, s.logsumexp(-1)))
    ]
    print(arm, "relative L2 of causal output and log-sum-exp", errors, flush=True)
    if arm == "vtc":
        assert max(errors) < 0.002


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("ref", "vtc"))
    parser.add_argument("--packed", action="store_true")
    opts = parser.parse_args()
    test(opts.arm, opts.packed)
