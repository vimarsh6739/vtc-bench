"""Compare the maximum subgradient and exercise saved-output pointer analysis."""

import argparse

import torch
import triton
import triton.language as tl
import vtc


@triton.jit
def distance(x, y, n, CHECK: tl.constexpr):
    pid = tl.program_id(0)
    if CHECK:
        if pid >= n:
            return
    # Compute the two valid rows for the sole pair by upper-bound search.
    hi = n - 1
    lo = 0
    for _ in range(2):
        mid = (lo + hi) // 2
        if mid * n - mid * (mid + 1) // 2 <= pid:
            lo = mid + 1
        else:
            hi = mid
    row = lo - 1
    col = pid - (row * n - row * (row + 1) // 2) + row + 1
    if CHECK:
        if row >= n or col >= n:
            return
    i = tl.arange(0, 4)
    a = tl.load(x + 4 * row + i)
    b = tl.load(x + i + 4 * col)
    val = tl.max(tl.abs(a - b), axis=0)
    tl.store(y + pid, val)


def offset(arm):
    from pathlib import Path
    import sys

    sys.path.insert(
        0, str(Path(__file__).resolve().parents[2] / ("flaggems-" + arm) / "src")
    )
    import flag_gems as fg

    a = torch.tensor([[10000.0, 10000.0]], device="cuda", requires_grad=True)
    b = torch.tensor([[10000.0, 10001.0]], device="cuda", requires_grad=True)
    x, y = [t.detach().cpu().double().requires_grad_() for t in (a, b)]
    dist = torch.linalg.vector_norm(x - y)
    expected = torch.autograd.grad(dist, (x, y))
    native = torch._euclidean_dist(a, b)
    direct = fg._euclidean_dist(a, b)
    assert dist.item() == direct.item() == 1.0
    hand = fg.euclidean_dist_backward(torch.ones_like(direct), a, b)
    print("Direct FP64", dist.item(), expected)
    print("Native GEMM", native.item(), torch.autograd.grad(native.sum(), (a, b)))
    print("FlagGems", direct.item(), "standalone backward", hand)
    if arm == "vtc":
        actual = torch.autograd.grad(direct.sum(), (a, b))
        print("Direct primal VTC", actual)
        for u, v in zip(actual, expected):
            torch.testing.assert_close(u.cpu().double(), v, atol=0, rtol=0)


def run(mode):
    if mode in ("ref", "vtc"):
        return offset(mode)

    x = torch.tensor([[0.0, 0.0, 0.0, 0.0], [1.0, -1.0, 1.0, 0.25]], device="cuda")
    y = x.new_empty(1)
    seed = x.new_tensor([3.0])
    dx = torch.zeros_like(x)
    a = x.cpu().double().requires_grad_()
    z = torch.pdist(a, p=float("inf"))
    (want,) = torch.autograd.grad(z, a, seed.cpu().double())
    guarded = mode == "guard"
    distance[(1,)](x, y, 2, guarded)
    torch.testing.assert_close(y.cpu(), z.float())
    rev = vtc.autodiff(
        distance, fast_math=True, zeroed_grad_args=("x",), saved_output_args=("y",)
    )
    rev[(1,)](vtc.Duplicated(x, dx), vtc.Duplicated(y, seed.clone()), 2, guarded)
    print("torch.pdist at the three tied coordinates", want[1, :3].tolist())
    print("Generated maximum", dx[1, :3].tolist())
    torch.testing.assert_close(dx.cpu(), want.float())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("guard", "ties", "ref", "vtc"))
    run(p.parse_args().mode)
