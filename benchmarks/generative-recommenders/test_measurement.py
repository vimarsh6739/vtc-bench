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

    def test_kernel_selection(self):
        from measurement import timed_event_indices

        pattern = ["zero dx", "seed copy", "reverse", "cast"]
        self.assertEqual(timed_event_indices(pattern, [], ["reverse"]), [2])
        step = ["host copy", "fwd", "zero dx", "bwd", "zero dw", "reduce"]
        self.assertEqual(timed_event_indices(step, ["fwd"], ["bwd", "reduce"]), [1, 3, 5])
        for invalid in (["bwd"], ["reduce", "bwd"], ["bwd", "bwd", "reduce"]):
            with self.assertRaisesRegex(RuntimeError, "Expected CUDA launches"):
                timed_event_indices(invalid, [], ["bwd", "reduce"])

    def test_aten_reference(self):
        from measurement import timed_event_indices

        ops = ["sum", "internal memset", "gemm", "gemm"]
        self.assertEqual(timed_event_indices(ops, [], []), [0, 1, 2, 3])
        step = ["descriptor setup", "primal", *ops]
        self.assertEqual(timed_event_indices(step, ["primal"], []), [1, 2, 3, 4, 5])
        with self.assertRaisesRegex(RuntimeError, "Missing ATen"):
            timed_event_indices(["primal"], ["primal"], [])

    def test_multi_launch_timing(self):
        from unittest.mock import Mock, patch

        import torch
        from measurement import measure

        # Two embedding launches have the same name, with a fill between
        # them. The median of the sums (9) differs from the sum of medians (4).
        events = []
        for key, (a, b) in enumerate(((50, 50), (1, 8), (2, 2), (8, 1))):
            events.append(
                SimpleNamespace(
                    name="cudaGraphLaunch",
                    id=key,
                    device_type=torch.autograd.DeviceType.CPU,
                    time_range=SimpleNamespace(start=len(events)),
                )
            )
            group = [("fill", 30), ("embed", a), ("fill", 40), ("embed", b)]
            # Long runs can drop the first warmup event at profiler startup.
            if not key:
                group = group[1:]
            for name, duration in group:
                timing = SimpleNamespace(start=len(events), elapsed_us=Mock(return_value=duration))
                events.append(
                    SimpleNamespace(
                        name=name, id=key, time_range=timing, device_type=torch.autograd.DeviceType.CUDA
                    )
                )
        graph, check = Mock(), Mock()
        with (
            patch("measurement.capture_graph", return_value=(graph, "grad")),
            patch("torch.cuda.synchronize"),
            patch("torch.profiler.profile") as profile,
        ):
            profile.return_value.__enter__.return_value.events.return_value = events
            row = measure(Mock(), [], ["embed", "embed"], "backward_kernels", check, 3)
            self.assertEqual(row["timed_event_indices"], [1, 3])
            self.assertEqual(row["runs_us"], {"backward_kernels": [9, 9, 9]})
            self.assertEqual(row["median_us"], {"backward_kernels": 9})
            self.assertEqual(graph.replay.call_count, 1 + 3 * (5 + 3))
            check.assert_called_with("grad")

            # A missing fill in a measured replay invalidates the trial even
            # when every timed Triton kernel is present.
            profile.return_value.__enter__.return_value.events.return_value = events[:-2] + events[-1:]
            with self.assertRaisesRegex(RuntimeError, "sequence changed"):
                measure(Mock(), [], ["embed", "embed"], "backward_kernels", check, 3)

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
