"""Measure the effect of scatter precision on the high-multiplicity gather."""

from argparse import ArgumentParser
import os
from pathlib import Path
import sys


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=["ref", "vtc"])
    parser.add_argument("--widen-reference", action="store_true")
    args = parser.parse_args()
    if args.widen_reference and args.arm != "ref":
        parser.error("The generated callback selects the accumulator internally")
    here = Path(__file__).resolve().parent
    src = here.parents[1] / ("flaggems-" + args.arm) / "src"
    sys.path.insert(0, str(src))
    cache = Path(os.environ.get("FLAGGEMS_CACHE_DIR", Path.home() / ".flaggems"))
    os.environ["FLAGGEMS_CACHE_DIR"] = str(cache / "vtc-bench" / args.arm)
    import torch
    from products import make
    import flag_gems as fg

    assert Path(fg.__file__).is_relative_to(src)
    torch.manual_seed(42)
    case = make(
        "cartesian_prod_generic",
        "dense",
        lambda *shape: torch.randn(shape),
        args.arm == "vtc",
    )
    xs = tuple(x.cuda().requires_grad_() for x in case.inputs.values())
    pts = tuple(x.detach().cpu().double().requires_grad_() for x in xs)
    y = fg.cartesian_prod(*xs)
    z = torch.cartesian_prod(*pts)
    seed = torch.randn(z.shape, generator=torch.Generator().manual_seed(43))
    gold = torch.autograd.grad(z, pts, seed.double())
    torch.testing.assert_close(y.cpu(), z.float(), rtol=0.0, atol=0.0)
    dy = seed.cuda()
    samples = []
    for _ in range(64):
        if args.widen_reference:
            gs = case.backward(xs, (y,), (dy,))
        else:
            gs = torch.autograd.grad(y, xs, dy, retain_graph=True)
        samples.append(torch.cat(gs))
    stacks = torch.stack(samples).cpu().double().split(2, dim=1)
    errors = torch.stack(
        [(a - b).norm(dim=1) / b.norm() for a, b in zip(stacks, gold)], dim=1
    )
    print(
        "maximum per-operand relative L2",
        float(errors.max()),
        "calls over 3e-6",
        int((errors.max(dim=1).values > 3.0e-6).sum()),
    )
    if args.widen_reference or args.arm == "vtc":
        assert errors.max() <= 3.0e-6


if __name__ == "__main__":
    main()
