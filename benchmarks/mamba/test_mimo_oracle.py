"""Check that the two upstream rotary layouts agree on CPU before testing MIMO."""

import itertools
import runpy
import unittest
from importlib.util import find_spec


@unittest.skipUnless(find_spec("torch"), "the FP64 references require PyTorch")
class MIMOOracleTest(unittest.TestCase):
    def test_step_vs_chunk(self):
        import torch
        from torch.nn import functional as F

        if __package__:
            from .mimo_composed import REFERENCES, inputs, recurrence
        else:
            from mimo_composed import REFERENCES, inputs, recurrence

        if not REFERENCES.exists():
            self.skipTest("Initialize mamba-ref for the optional MIMO reference check")
        tests = runpy.run_path(str(REFERENCES))
        step, chunk = tests["mamba3_MIMO_step_ref"], tests["mamba3_MIMO_chunk_ref"]
        data, seed, c = inputs()

        for bounds in ((0, 48), (0, 13, 31, 48)):
            with self.subTest(bounds=bounds):
                x = {k: v.double().requires_grad_() for k, v in data.items()}
                y = recurrence(step, x, bounds)
                # Native channel order for the chunked oracle. Compute its angle
                # and decay inputs here so all 14 gradients can be checked.
                pieces = []
                for a, b in itertools.pairwise(bounds):
                    q, k, v, angle, gate = (x[name][:, a:b] for name in ("Q", "K", "V", "Angles", "Z"))
                    dt, adt, trap = (x[name][:, :, a:b] for name in ("DT", "ADT", "Trap"))
                    theta = (angle.tanh() * dt.transpose(1, 2).unsqueeze(-1) * torch.pi).cumsum(1)
                    p = F.pad(adt, (0, (a - b) % c)).unflatten(-1, (-1, c)).cumsum(-1)
                    prefix, suffix = (z.flatten(-2)[..., : b - a] for z in (p, p[..., -1:] - p))
                    out, *_ = chunk(
                        q,
                        k,
                        v,
                        x["Q_bias"],
                        x["K_bias"],
                        x["MIMO_V"],
                        x["MIMO_Out"],
                        gate,
                        x["MIMO_Z"],
                        theta,
                        prefix,
                        suffix,
                        dt,
                        trap,
                        x["D"],
                        chunk_size=c,
                        rotary_dim_divisor=4,
                        dtype=torch.float64,
                    )
                    pieces.append(out)
                other = torch.cat(pieces, 1)
                torch.testing.assert_close(y, other, atol=1e-10, rtol=1e-10)
                left, right = (torch.autograd.grad(t, tuple(x.values()), seed.double()) for t in (y, other))
                for k, lhs, rhs in zip(x, left, right, strict=True):
                    torch.testing.assert_close(lhs, rhs, atol=1e-10, rtol=1e-10, msg=k)
