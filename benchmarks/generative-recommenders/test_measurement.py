"""Exercise the worker's numeric gate and metadata without running a GPU kernel."""

from types import SimpleNamespace
import unittest
from importlib.util import find_spec


@unittest.skipUnless(find_spec("torch") and find_spec("triton"), "requires the worker packages")
class MeasurementTest(unittest.TestCase):
    def test_strict_check(self):
        import torch
        from measurement import compare

        want = {"d_w": torch.ones(2, dtype=torch.float64)}
        got = {"d_w": torch.tensor([1.0, 1.04])}
        self.assertRaises(AssertionError, compare, got, want, False)
        failures = []
        errors = compare(got, want, False, failures=failures, stage="first")
        self.assertEqual(failures, [dict(output="d_w", stage="first", **errors["d_w"])])
        self.assertGreater(errors["d_w"]["l2"], errors["d_w"]["limits"][0])
        self.assertRaises(AssertionError, compare, {}, want, False, failures=[])
        got["d_w"][1] = float("nan")
        self.assertRaises(AssertionError, compare, got, want, False, failures=[])

    def test_fp8_zero_sign(self):
        import torch
        from measurement import compare

        expected = {"codes": torch.tensor([0.0], dtype=torch.float64)}
        actual = {"codes": torch.tensor([-0.0]).to(torch.float8_e4m3fn)}
        failures = []
        result = compare(actual, expected, False, failures=failures)
        self.assertEqual(result["codes"]["l2"], 0)
        self.assertEqual(failures[0]["code_mismatches"], 1)

    def test_replay_checks(self):
        from unittest.mock import Mock, patch
        from measurement import validate_replays

        graph, call, check = Mock(), Mock(), Mock()
        with patch("measurement.capture_graph", return_value=(graph, "result")) as capture:
            self.assertEqual(validate_replays(call, check, "backward"), {"backend": "cuda-graph", "count": 3})
            capture.assert_called_once_with(call)
            self.assertEqual(graph.replay.call_count, 3)
            self.assertEqual(check.call_count, 3)
            check.assert_called_with("result", "backward-replay-3")
            call.assert_not_called()
            self.assertEqual(
                validate_replays(call, check, "step", eager=True), {"backend": "eager", "count": 3}
            )
            self.assertEqual(call.call_count, 3)
            self.assertEqual(check.call_count, 6)
            capture.assert_called_once()
            check.assert_called_with(call.return_value, "step-replay-3")

    def test_specialization(self):
        from measurement import specialization

        source = SimpleNamespace(
            fn=SimpleNamespace(arg_names=["X", "BLOCK", "flags", "bias"]),
            constants={(1,): 16, (2, 1): True, (3,): None},
        )
        self.assertEqual(specialization(source), {"BLOCK": 16, "flags[1]": True, "bias": None})

    def test_seed_metadata(self):
        from measurement import describe

        fn = SimpleNamespace(file_name="triton/join.py", def_file_line_number=8, arg_names=[])
        metadata = SimpleNamespace(num_ctas=1, num_warps=4, num_stages=3, shared=0)
        kernel = SimpleNamespace(
            src=SimpleNamespace(fn=fn, constants={}),
            metadata=metadata,
            name="join",
            n_regs=16,
            n_spills=0,
            asm={"cubin": b"example"},
        )
        forward = describe(kernel, (1, 1, 1), "forward")
        self.assertEqual(forward["vtc_readonly_seeds"], [])
        self.assertEqual(forward["vtc_unused_args"], [])
        self.assertEqual(forward["vtc_unused_outputs"], [])
        metadata.vtc_readonly_seeds = ("OutB", "OutA")
        metadata.vtc_unused_args = (4, 1)
        metadata.vtc_unused_outputs = ("OutB",)
        reverse = describe(kernel, (1, 1, 1), "backward")
        self.assertEqual(reverse["vtc_readonly_seeds"], ["OutA", "OutB"])
        self.assertEqual(reverse["vtc_unused_args"], [1, 4])
        self.assertEqual(reverse["vtc_unused_outputs"], ["OutB"])
