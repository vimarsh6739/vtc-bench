"""Check the two CPU SISO references without any Mamba or CUDA imports."""

import math
import unittest
from importlib.util import find_spec


@unittest.skipUnless(find_spec("torch"), "the FP64 references require PyTorch")
class SISOOracleTest(unittest.TestCase):
    def test_angular_gradients(self):
        import torch

        if __package__:
            from .siso import recurrence
            from .siso_rounding import oracle
        else:
            from siso import recurrence
            from siso_rounding import oracle

        rng = torch.Generator().manual_seed(0)

        def rand(*shape):
            return torch.randn(*shape, dtype=torch.float64, generator=rng)

        n, t, p = 16, 39, 8
        inputs = {
            "Q": rand(1, t, 1, n),
            "K": rand(1, t, 1, n),
            "V": rand(1, t, 1, p),
            "Z": rand(1, t, 1, p),
            "Angles": rand(1, t, 1, n // 4),
            "ADT": -0.1 * rand(1, 1, t).abs(),
            "DT": rand(1, 1, t),
            "Trap": rand(1, 1, t),
            "Q_bias": rand(1, n),
            "K_bias": rand(1, n),
            "D": rand(1),
        }
        state = (rand(1, 1, n // 4), rand(1, 1, p, n), rand(1, 1, n), rand(1, 1, p))
        a, dt, init = (x.requires_grad_() for x in (inputs["Angles"], inputs["DT"], state[0]))
        theta = (a.tanh() * math.pi * dt.transpose(-2, -1).unsqueeze(-1)).cumsum(1) + init
        theta = theta.remainder(2 * math.pi)
        y, s, k, v = recurrence(
            **(inputs | {"Angles": theta}), init_ssm=state[1], init_k=state[2], init_v=state[3]
        )
        outputs = (y, theta[:, -1], s, k)
        seeds = tuple(rand(*x.shape) for x in (*outputs, v))
        angle_seed = torch.autograd.grad((y, s, k), theta, (seeds[0], seeds[2], seeds[3]), retain_graph=True)[
            0
        ]
        isolated = oracle(inputs | {"Input_States": state}, seeds, supplied=theta.detach()[0, :, 0])
        torch.testing.assert_close(isolated, angle_seed[0, :, 0], atol=1e-10, rtol=1e-10)
        grads = torch.autograd.grad(outputs, (a, dt, init), seeds[:4])
        for packed in (False, True):
            check = oracle(inputs | {"Input_States": state}, seeds, packed=packed)
            for expected, actual in zip(grads, check, strict=True):
                torch.testing.assert_close(actual, expected.squeeze(), atol=1e-10, rtol=1e-10)
