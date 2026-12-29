"""Compare join and gather forms of a small repeated butterfly."""

import argparse
import torch, triton, triton.language as tl, vtc


@triton.jit
def stage(x, y, style: tl.constexpr, N: tl.constexpr):
    i = tl.arange(0, N)
    v = tl.load(x + i)
    for j in tl.static_range(0, 5):
        if style == "join":
            m = tl.reshape(v, (N // 2, 2))
            a = tl.reshape(
                tl.gather(m, tl.full((N // 2, 1), 0, tl.int32), axis=1), (N // 2,)
            )
            b = tl.reshape(
                tl.gather(m, tl.full((N // 2, 1), 1, tl.int32), axis=1), (N // 2,)
            )
            v = tl.reshape(tl.join(a + b, a - b), (N,))
        else:
            partner = tl.gather(v, i ^ (1 << j), axis=0)
            v = tl.where((i & (1 << j)) == 0, v + partner, partner - v)
    tl.store(y + i, v)


def check(s):
    torch.manual_seed(17)
    x = torch.randn(32, device="cuda")
    y = torch.empty_like(x)
    g = torch.randn_like(x)
    dx = torch.zeros_like(x)
    a = x.double().cpu().requires_grad_()
    f = a
    for j in range(5):
        u, w = f.reshape(-1, 2, 1 if s == "join" else 2**j).unbind(1)
        f = torch.stack((u + w, u - w), 1).reshape(-1)
    (want,) = torch.autograd.grad(f, a, g.double().cpu())
    stage[(1,)](x, y, s, 32)
    torch.testing.assert_close(f.float(), y.cpu())
    vtc.autodiff(stage, fast_math=True, zeroed_grad_args=("x",))[(1,)](
        vtc.Duplicated(x, dx), vtc.DuplicatedNoNeed.from_seed(g), s, 32
    )
    torch.testing.assert_close(want.float(), dx.cpu())
    print(s, "passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("join", "gather"))
    check(parser.parse_args().case)
