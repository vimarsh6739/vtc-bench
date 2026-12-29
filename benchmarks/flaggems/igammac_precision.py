"""Check large-shape regularized gamma and its x VJP at 70 digits."""

import argparse
from importlib import import_module
from pathlib import Path
import sys

import mpmath as mp
from scipy.special import gammaincc
import torch


def main(arm):
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / ("flaggems-" + arm) / "src"))
    m = import_module("flag_gems.ops.igammac")
    mp.mp.dps = 70
    a = torch.tensor(
        [
            0.125,
            0.35,
            0.71,
            1.25,
            1.95,
            2.01,
            3.47,
            5.25,
            21,
            32,
            48,
            128,
            256,
            256,
            400,
            1000,
        ],
        device="cuda",
        dtype=torch.float64,
    )
    x = torch.tensor(
        [
            0.2,
            0.73,
            0.4,
            2.0,
            0.51,
            3.25,
            4.75,
            2.8,
            21,
            32,
            48.125,
            127,
            255.75,
            256,
            401,
            1015,
        ],
        device=a.device,
        dtype=a.dtype,
        requires_grad=True,
    )
    g = torch.linspace(-1.5, 1.25, len(x), device=x.device, dtype=x.dtype)
    y = m.igammac_vtc(a, x) if arm == "vtc" else m.igammac(a, x)
    (dx,) = torch.autograd.grad(y, x, g)
    z = torch.igammac(a.cpu(), x.detach().cpu())
    print(arm, "a x  FlagGems   torch   SciPy   dx  torch dx (absolute errors)")
    xc = x.detach().cpu().requires_grad_()
    (torch_dx,) = torch.autograd.grad(torch.igammac(a.cpu(), xc), xc, g.cpu())
    for aa, xx, yy, zz, gg, dd, dt in zip(
        *[t.tolist() for t in (a, x, y, z, g, dx, torch_dx)]
    ):

        def q(v):
            return mp.gammainc(aa, v, mp.inf, regularized=True)

        value = q(xx)
        slope = mp.diff(q, xx) * gg
        errors = [abs(float(result - value)) for result in (yy, zz, gammaincc(aa, xx))]
        errors.extend([abs(float(dd - slope)), abs(float(dt - slope))])
        print(aa, xx, *[f"{e:.4g}" for e in errors])
        assert max(errors[0], errors[2], errors[4]) < 1e-11
        if arm == "vtc":
            assert errors[3] < 1e-11


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("ref", "vtc"))
    main(parser.parse_args().arm)
