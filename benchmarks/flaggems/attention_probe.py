"""Online softmax with an additive bias. No FlagGems dependency."""

import argparse
import torch
import triton
import triton.language as tl
import vtc


@triton.jit
def biased(
    q,
    k,
    v,
    bias,
    scale,
    lse,
    y,
    qs,
    ks,
    vs,
    bs,
    heads,
    qb,
    qh,
    kb,
    kh,
    vb,
    vh,
    ob,
    oh,
    bb,
    bh,
):
    b = (tl.program_id(1) // heads).to(tl.int64)
    h = (tl.program_id(1) % heads).to(tl.int64)
    bias = bias + b * bb + h * bh
    q = q + b * qb + h * qh
    y = y + b * ob + h * oh
    k = k + b * kb + h * kh
    v = v + b * vb + h * vh
    lse = lse + tl.program_id(1) * 33
    i = tl.program_id(0) * 32 + tl.arange(0, 32)
    d = tl.arange(0, 32)
    qoff = qs * i[:, None] + d[None, :]
    x = tl.load(q + qoff, (i[:, None] < 33) & (d[None, :] < 32), 0.0)
    out = tl.full((32, 32), 0.0, tl.float32)
    m = tl.full((32,), -float("inf"), tl.float32)
    z = tl.full((32,), 1.0, tl.float32)
    n = tl.arange(0, 16)
    kp = k + n[None, :] * ks + d[:, None]
    vp = v + n[:, None] * vs + d[None, :]
    maskptr = bias + bs * i[:, None] + n[None, :]
    for base in range(0, 37, 16):
        j = base + tl.arange(0, 16)
        key = tl.load(kp + base * ks, (j[None, :] < 37) & (d[:, None] < 32), 0.0)
        dot = tl.dot(x, key, allow_tf32=False)
        maskval = tl.load(maskptr + base, (i[:, None] < 33) & (j[None, :] < 37), 0.0)
        s = dot * (scale * 1.44269504) + maskval.to(tl.float32) * 1.44269504
        s = tl.where(j[None, :] < 37, s, -float("inf"))
        new = tl.maximum(m, tl.max(s, 1))
        shift = tl.where(new == -float("inf"), 0.0, new)
        p = tl.math.exp2(s - shift[:, None])
        sm = tl.sum(p, 1)
        a = tl.math.exp2(m - shift)
        z = z * a + sm
        out = out * a[:, None]
        value = tl.load(vp + base * vs, (j[:, None] < 37) & (d[None, :] < 32), 0.0)
        out = tl.dot(p.to(tl.float16), value, out, allow_tf32=False)
        m = new
    tl.store(lse + i, m + tl.math.log2(z), i < 33)
    tl.store(
        y + qoff,
        (out / tl.where(z == 0.0, 1.0, z)[:, None]).to(tl.float16),
        (i[:, None] < 33) & (d[None, :] < 32),
    )


def run(warps, wide):
    torch.manual_seed(42)

    def data(m, n=32):
        return (torch.randn(2, m, n, device="cuda") * 0.5).half()

    q, k, v, bias = (
        data(33),
        data(37),
        data(37),
        torch.randn(33, 37, device="cuda", dtype=torch.float16) * 0.5,
    )
    points = [p.cpu().double().requires_grad_() for p in (q, k, v)]
    lse = q.new_empty(2, 33, dtype=torch.float32)
    out, seed = torch.empty_like(q), torch.randn_like(q)
    dx = [torch.zeros_like(p) for p in (q, k, v)]
    scale = 32 ** (-0.5)
    ref = (
        scale * points[0] @ points[1].transpose(-1, -2) + bias.cpu().double()
    ).softmax(-1) @ points[2]
    want = torch.autograd.grad(ref, points, seed.cpu().double())
    if wide:
        bias = bias.float()
    strides = (
        32,
        32,
        32,
        37,
        2,
        33 * 64,
        33 * 32,
        37 * 64,
        37 * 32,
        37 * 64,
        37 * 32,
        33 * 64,
        33 * 32,
        0,
        0,
    )
    launch = dict(num_warps=warps, num_stages=1)
    biased[(2, 2, 1)](q, k, v, bias, scale, lse, out, *strides, **launch)
    reverse = vtc.autodiff(
        biased, fast_math=True, strong_zero=True, zeroed_grad_args=("q", "k", "v")
    )
    reverse[(2, 2, 1)](
        *(vtc.Duplicated(x, g) for x, g in zip((q, k, v), dx)),
        vtc.Const(bias),
        scale,
        vtc.Const(lse),
        vtc.DuplicatedNoNeed.from_seed(seed),
        *strides,
        **launch,
    )
    errors = [
        float((z.cpu().double() - w.detach()).norm() / w.detach().norm())
        for z, w in zip((out, *dx), (ref, *want))
    ]
    print(warps, bias.dtype, "relative L2 of output, dQ, dK and dV", errors, flush=True)
    return all(e < 0.002 for e in errors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warps", type=int, default=4)
    parser.add_argument("--wide", action="store_true")
    args = parser.parse_args()
    assert run(args.warps, args.wide)
