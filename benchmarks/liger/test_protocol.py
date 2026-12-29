"""CPU tests for the Liger inventory, correctness checks and timing cache."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

if __package__:
    from . import measurement
    from .benchmark import compact_mlp_tiles, report
    from .cases import COMPOSITES, EXCLUDED, HOST_SYNC, OPS, inventory
else:
    import measurement
    from benchmark import compact_mlp_tiles, report
    from cases import COMPOSITES, EXCLUDED, HOST_SYNC, OPS, inventory


class Protocol(unittest.TestCase):
    def test_inventory(self):
        source = Path(__file__).resolve().parents[2] / "liger-ref/src/liger_kernel/ops/__init__.py"
        if source.exists():
            self.assertEqual(inventory(source), len(OPS) + len(EXCLUDED))
        self.assertTrue(COMPOSITES | HOST_SYNC <= OPS.keys())
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test.py"
            imports = ", ".join([*OPS.values(), *EXCLUDED])
            path.write_text("from fake import " + imports + ", NewFunction")
            with self.assertRaisesRegex(ValueError, "NewFunction"):
                inventory(path)

    def test_oracle(self):
        ref = {"output": torch.ones(50, dtype=torch.float64), "dx": torch.zeros(2, dtype=torch.float64)}
        got = {k: x.float() for k, x in ref.items()}
        self.assertEqual(measurement.check(got, ref, torch.float32)["dx"]["l2"], 0)
        for value in (1.0, float("nan"), float("inf")):
            got["dx"][0] = value
            with self.assertRaisesRegex(AssertionError, "dx"):
                measurement.check(got, ref, torch.float32)
        del got["dx"]
        with self.assertRaises(ValueError):
            measurement.check(got, ref, torch.float32)
        # Passing the L2 check alone is insufficient.
        got["dx"] = ref["dx"]
        got["output"][0] += 4e-5
        with self.assertRaisesRegex(AssertionError, "output"):
            measurement.check(got, ref, torch.float32)

    def test_fingerprint(self):
        x = torch.arange(16).reshape(4, 4)
        seed = torch.ones(8, dtype=torch.bfloat16)
        key = measurement.fingerprint([x, seed])
        self.assertEqual(key, measurement.fingerprint([x.clone(), seed.clone()]))
        for data in ([x.T, seed], [x, seed * 2], [x, seed.float()]):
            self.assertNotEqual(key, measurement.fingerprint(data))

    def test_only_one_generated_kernel(self):
        observe = measurement.validate_dispatch
        fwd = dict(name="normal", phase="forward")
        bwd = dict(name="custom", phase="backward")
        vjp = dict(name="revdiffe_forward", phase="backward")
        single = SimpleNamespace(phase="backward", launches=1)
        self.assertEqual(observe([fwd, vjp], single, True, "op"), vjp["name"])
        self.assertEqual(observe([fwd, bwd], single, False, "op"), bwd["name"])
        for launches, generated in (
            ([fwd, bwd], True),
            ([vjp], False),
            ([bwd, vjp], True),
            ([{**vjp, "phase": "forward"}], True),
        ):
            with self.assertRaises(RuntimeError):
                observe(launches, single, generated, "op")
        composite = SimpleNamespace(phase="backward", launches=2)
        self.assertIsNone(observe([fwd, vjp, vjp], composite, True, "mhc_coeffs"))
        # Sequence GRPO reverses two launches even though token GRPO
        # uses one. The case determines the measurement boundary.
        self.assertIsNone(observe([fwd, vjp, vjp], composite, True, "grpo"))
        self.assertIsNone(observe([fwd, bwd], composite, False, "grpo"))
        with self.assertRaises(RuntimeError):
            observe([fwd], composite, False, "grpo")

        self.assertIsNone(observe([fwd, bwd, bwd], single, False, "mlp"))
        self.assertIsNone(observe([fwd, vjp], single, True, "mlp"))
        for launches, generated in (
            ([fwd], False),
            ([fwd, bwd], False),
            ([fwd, bwd], True),
            ([fwd, vjp, bwd], True),
        ):
            with self.assertRaises(RuntimeError):
                observe(launches, single, generated, "mlp")

    def test_shared_kernel_names(self):
        row = dict(
            phase="backward",
            target="rope",
            events=["rope", "copy", "rope"],
            kernels=[dict(name="rope", phase=phase) for phase in ("forward", "backward")],
        )
        self.assertEqual(measurement.target_index(row), 2)
        self.assertEqual(measurement.target_index(dict(row, phase="forward")), 0)
        with self.assertRaises(RuntimeError):
            measurement.target_index(dict(row, events=["rope"]))

    def test_trace_markers(self):
        spin = SimpleNamespace(name="spin_kernel(long)")
        op = SimpleNamespace(name="revdiffe")
        self.assertEqual(measurement.after_marker([spin, spin, op]), [op])
        for events in ([], [op], [spin]):
            with self.assertRaises(RuntimeError):
                measurement.after_marker(events)

    def test_exclude_resets(self):
        def event(name, us):
            return SimpleNamespace(name=name, time_range=SimpleNamespace(elapsed_us=lambda: us))

        reset, step = [event("copy", 50)], [event("primal", 3), event("reverse", 5)]
        with patch.object(measurement, "profile", side_effect=[reset] + [(reset + step) * 59] * 3):
            runs = measurement.timings(lambda: None, lambda: None, ["primal", "reverse"], 1)
        self.assertEqual(runs, {"gpu_step": [8, 8, 8], "kernel": [5, 5, 5]})
        with patch.object(measurement, "profile", side_effect=[reset, step]):
            with self.assertRaisesRegex(RuntimeError, "sequence"):
                measurement.timings(lambda: None, lambda: None, ["primal", "reverse"], 1)

    def test_compact_mlp_preserves_hooks_and_scope(self):
        hook = object()
        original = [SimpleNamespace(kwargs={"BLOCK_M": 64}, num_warps=4, num_stages=3, pre_hook=hook)]
        cache = {"existing": True}
        a, b, c = [SimpleNamespace(configs=original, cache=cache) for _ in range(3)]
        mlp = SimpleNamespace(_launch_projection=a, _swiglu_kernel_forward=b, _swiglu_kernel_backward_dI=c)
        for generated, targets in ((True, (a,)), (False, (b, c))):
            with contextlib.ExitStack() as stack:
                compact_mlp_tiles(stack, mlp, generated)
                for tuner in targets:
                    self.assertEqual(tuner.cache, {})
                    self.assertEqual([cfg.num_warps for cfg in tuner.configs], [4, 8])
                    for cfg in tuner.configs:
                        self.assertIs(cfg.pre_hook, hook)
                        self.assertEqual(cfg.kwargs["BLOCK_M"], 32)
                        self.assertEqual(cfg.num_stages, 1)
                self.assertIs((b if generated else a).configs, original)
            for tuner in (a, b, c):
                self.assertIs(tuner.configs, original)
                self.assertIs(tuner.cache, cache)
            self.assertEqual(original[0].kwargs, {"BLOCK_M": 64})

    def test_matched_pairs_and_retiming(self):
        shared = dict(
            op="op",
            inputs="sha",
            shapes={},
            outputs={},
            device="gpu",
            torch="a",
            triton="b",
            seed=1,
            dtype="fp16",
            small=True,
            phase="backward",
            protocol=3,
            cuda="c",
            tf32="0",
            precision="ieee",
            replay="graph",
        )

        def row(arm, code, us):
            return dict(
                signature=dict(shared, arm=arm, kernels=[code]),
                runs_us=dict(kernel=[us, us, 1000], gpu_step=[us + 10]),
            )

        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            path = Path(folder) / "test.json"
            old = row("vtc", "old", 12)
            a, b = row("ref", "a", 4), row("vtc", "b", 6)
            for k in shared:
                wrong = row("vtc", "b", 6)
                wrong["signature"][k] = "mismatch"
                with self.assertRaisesRegex(ValueError, k):
                    report("op", path, [], a, wrong)
            compact = row("ref", "a", 4)
            compact["signature"]["mlp_tiles"] = "compact"
            with self.assertRaisesRegex(ValueError, "tile settings"):
                report("op", path, [], compact, b)
            report("op", path, [old, row("ref", "a", 5)], a, b)
            saved = json.loads(path.read_text())
            self.assertEqual(saved["measurements"], [old, a, b])
            self.assertEqual(saved["vtc_over_liger"], dict(kernel=1.5, gpu_step=16 / 14))


if __name__ == "__main__":
    unittest.main()
