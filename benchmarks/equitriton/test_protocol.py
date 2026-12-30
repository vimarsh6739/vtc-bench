"""Protocol and oracle tests. No CUDA device required."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

if __package__:
    from . import benchmark
    from .cases import CASES, ROOT, definitions, inventory
    from .workload import check, fingerprint, oracle
else:
    import benchmark
    from cases import CASES, ROOT, definitions, inventory
    from workload import check, fingerprint, oracle


class Inventory(unittest.TestCase):
    def test_controls_and_projection_counts(self):
        self.assertEqual(len(CASES), 16)
        self.assertEqual({k for k, c in CASES.items() if c.control}, {"direct-0", "cumulative-1"})
        self.assertEqual([c.width for c in CASES.values()], [*range(1, 22, 2), 9, 3, 8, 15, 24])

    def test_pinned_definitions(self):
        if not all((ROOT / f"equitriton-{arm}/src").is_dir() for arm in ("ref", "vtc")):
            self.skipTest("initialize both EquiTriton submodules")
        self.assertEqual(inventory(), (31, 16, 15))

    def test_scan_scripts_and_notebooks(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            code = "@triton.jit()\ndef new_kernel(): pass\n"
            script = path / "main.py"
            script.write_text(code)
            self.assertEqual(list(definitions(path)), [("main.py", "new_kernel")])
            script.write_text(code * 2)
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                definitions(path)
            script.unlink()
            cells = [{"cell_type": "code", "source": code.splitlines(keepends=True)}]
            (path / "extra.ipynb").write_text(json.dumps({"cells": cells}))
            with self.assertRaisesRegex(ValueError, "extra.ipynb"):
                definitions(path)

    def test_rejects_other_precision_changes(self):
        if not all((ROOT / f"equitriton-{arm}/src").is_dir() for arm in ("ref", "vtc")):
            self.skipTest("initialize both EquiTriton submodules")
        reference, generated = (definitions(ROOT / f"equitriton-{arm}") for arm in ("ref", "vtc"))
        kernel = generated["src/equitriton/sph_harm/direct/y_5.py", "fifth_order_fwd"]
        guard, = (stmt for stmt in kernel.body if hasattr(stmt, "test"))
        guard.body[0].value.elts[0].args[0].attr = "float64"
        with patch(f"{inventory.__module__}.definitions", side_effect=[reference, generated]):
            with self.assertRaisesRegex(ValueError, "Unexpected primal edit.*fifth_order_fwd"):
                inventory()


class Oracle(unittest.TestCase):
    def test_homogeneous_polynomials(self):
        # Contract Euler's identity with a nonuniform cotangent. Mixed
        # orders weight each output component by its own degree.
        generator = torch.Generator().manual_seed(6739)
        xyz = torch.randn(7, 3, generator=generator, dtype=torch.float64)
        for case in CASES.values():
            with self.subTest(op=case.name):
                seed = torch.randn(7, case.width, generator=generator, dtype=torch.float64)
                out, dx = oracle(case, xyz, seed)
                degrees = [d for d in range(case.order + 1) for _ in range(2 * d + 1)]
                degree = torch.tensor(degrees[-case.width :])
                self.assertEqual(out.shape, seed.shape)
                self.assertEqual(dx.shape, xyz.shape)
                torch.testing.assert_close(
                    (xyz * dx).sum(-1), (seed * out * degree).sum(-1), rtol=1e-11, atol=1e-11
                )
                if case.name == "direct-0":
                    self.assertTrue((dx == 0).all())

    def test_both_norms_and_unwritten_outputs(self):
        expected = torch.ones(256, dtype=torch.float64)
        actual = expected.float()
        self.assertTrue(check(actual, expected)["passed"])
        actual[0] = 1.00002
        result = check(actual, expected)
        self.assertLess(result["l2"], 3e-6)
        self.assertFalse(result["passed"])
        actual.fill_(1.000006)
        result = check(actual, expected)
        self.assertLess(result["linf"], 1e-5)
        self.assertFalse(result["passed"])
        for value in (float("inf"), float("nan")):
            actual[0] = value
            with self.assertRaises(AssertionError):
                check(actual, expected)
        for wrong in (expected.float(), expected[:-1]):
            with self.assertRaises(ValueError):
                check(actual, wrong)

    def test_fingerprint_includes_layout_and_cotangent(self):
        x = torch.ones(3, 3, dtype=torch.bfloat16)
        seed = torch.arange(3.0)
        key = fingerprint([x, seed])
        self.assertEqual(key, fingerprint([x.clone(), seed.clone()]))
        for values in ([x.T, seed], [x, seed + 1], [x, seed.half()]):
            self.assertNotEqual(key, fingerprint(values))
        # A contiguous singleton column can still have a non-unit stride.
        self.assertNotEqual(fingerprint([x[:1, 0]]), fingerprint([x[0, :1]]))


class Dispatch(unittest.TestCase):
    def test_exactly_one_expected_backward(self):
        work = SimpleNamespace(case=CASES["direct-2"], grid=(5,), generated=True, special=False)
        vjp = SimpleNamespace(name="revdiffesecond_order_fwd")
        hand = SimpleNamespace(name="second_order_bwd")
        with patch.object(benchmark, "describe", side_effect=lambda kernel, grid: kernel.name):
            validate = benchmark.validate_dispatch
            self.assertEqual(validate(work, [(vjp, (5, 1, 1))]), vjp.name)
            for launches in ([], [(hand, (5,))], [(vjp, (4,))], [(vjp, (5,))] * 2):
                with self.assertRaises(RuntimeError):
                    validate(work, launches)
            work.generated = False
            self.assertEqual(validate(work, [(hand, (5,))]), hand.name)
            with self.assertRaises(RuntimeError):
                validate(work, [(vjp, (5,))])
            work.special = True
            self.assertIsNone(validate(work, []))
            with self.assertRaises(RuntimeError):
                validate(work, [(hand, (5,))])

    def test_equivalence_and_ratio(self):
        case = CASES["direct-2"]
        launch = dict(grid=[1], warps=4, stages=3)
        ref = dict(
            passed=True,
            inputs_sha256="x",
            output_sha256="y",
            environment="gpu",
            grid=[1],
            constexpr=[64],
            limits=[3e-6, 1e-5],
            backward=launch,
            diagnostics={},
        )
        pair = benchmark.pair
        self.assertIsNone(pair(case, ref, ref))
        hand = dict(ref, median_us=2)
        vjp = dict(ref, median_us=3)
        self.assertEqual(pair(case, hand, vjp), 1.5)
        self.assertIsNone(pair(case, hand, dict(vjp, passed=False)))
        self.assertIsNone(pair(case, dict(hand, passed=False), vjp))
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            pair(case, hand, ref)
        for key in ("grid", "inputs_sha256", "environment", "output_sha256", "constexpr", "limits"):
            with self.assertRaises(ValueError):
                pair(case, hand, dict(vjp, **{key: "changed"}))
        for key in launch:
            with self.assertRaises(ValueError):
                pair(case, hand, dict(vjp, backward=dict(launch, **{key: "changed"})))
        corrected = dict(vjp, output_sha256="corrected")
        with self.assertRaisesRegex(ValueError, "order-eight"):
            pair(CASES["direct-8"], hand, corrected)
        observed = dict(hand, diagnostics={"frozen_y_vs_e3nn": {"l2": 0.1}})
        self.assertEqual(pair(CASES["direct-8"], observed, corrected), 1.5)

    def test_independently_selected_tiles(self):
        def row(block, warps):
            grid = [(4099 + block - 1) // block]
            return dict(
                environment="gpu",
                passed=True,
                schedule="tuned",
                inputs_sha256="x",
                output_sha256="y",
                rows=4099,
                limits=(3e-6, 1e-5),
                constexpr=[block, 12297, 20495, 0, 5],
                grid=grid,
                backward=dict(grid=grid, warps=warps, stages=3),
                autotune_trials=[
                    {
                        "block": b,
                        "warps": w,
                        "quantiles_us": [1.0, 0.9, 1.1] if (b, w) == (block, warps) else [1.0, 1.0, 1.2],
                    }
                    for b, w in benchmark.SCHEDULES
                ],
            )

        ref, vjp = row(32, 1), row(128, 4)
        pair, case = benchmark.pair, CASES["direct-2"]
        self.assertIsNone(pair(case, ref, vjp))
        for bad in (
            dict(vjp, schedule="compact"),
            dict(vjp, rows=4098),
            dict(vjp, grid=[33, 1]),
            dict(vjp, constexpr=[128, 12297, 20495, 0, 6]),
            dict(vjp, backward=dict(vjp["backward"], warps=1)),
            dict(vjp, autotune_trials=vjp["autotune_trials"][1:]),
            dict(vjp, autotune_trials=ref["autotune_trials"]),
            dict(vjp, autotune_trials=[dict(t, quantiles_us=None) for t in vjp["autotune_trials"]]),
        ):
            with self.assertRaises(ValueError):
                pair(case, ref, bad)


def event(name, duration):
    return SimpleNamespace(name=name, time_range=SimpleNamespace(elapsed_us=lambda: duration))


class Timing(unittest.TestCase):
    def test_target_only_and_pytorch_control(self):
        kernel = {"name": "vjp"}
        trace = []
        for index in range(benchmark.REPLAYS):
            duration = 2 if benchmark.TRIM <= index < benchmark.REPLAYS - benchmark.TRIM else 90
            trace.extend([event("reset", 3), event("copy", 4), event("vjp", duration)])
        self.assertEqual(benchmark.trial(trace, kernel, False), (["reset", "copy", "vjp"], 2))
        self.assertEqual(benchmark.trial(trace, kernel, True)[1], 9)
        self.assertEqual(benchmark.trial(trace, None, True)[1], 9)

    def test_reject_ambiguous_or_missing_data(self):
        valid = [event("vjp", 1)] * benchmark.REPLAYS
        for trace in (
            [],
            valid[:-1],
            valid * 2,
            [event("other", 1)] * benchmark.REPLAYS,
            [event("vjp", 0)] * benchmark.REPLAYS,
        ):
            with self.assertRaises(RuntimeError):
                benchmark.trial(trace, {"name": "vjp"}, False)


if __name__ == "__main__":
    unittest.main()
