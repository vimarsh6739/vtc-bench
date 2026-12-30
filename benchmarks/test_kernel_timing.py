"""Unit checks for the kernel-only Triton tuning objective."""

import unittest
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import Mock, patch

if __package__:
    from .kernel_timing import kernel_timing, profile, trial
else:
    from kernel_timing import kernel_timing, profile, trial


class KernelTimingTest(unittest.TestCase):
    def test_candidate_only_times_one_kernel(self):
        def event(name, duration):
            return SimpleNamespace(name=name, time_range=SimpleNamespace(elapsed_us=lambda: duration))

        trace = []
        for t in (99, 2, 4, 3, 99):
            trace.extend((event("fill", 100), event("vjp", t), event("copy", 200)))
        self.assertEqual(trial(trace, "vjp", 5, 1, (0.5, 0, 1)), [0.003, 0.002, 0.004])
        for invalid in (
            trace[1:],
            trace[:3] + trace[3:6][::-1] + trace[6:],
            [event("vjp", 1)] * 10,
            [event("copy", 1)] * 5,
            [event("vjp", -1)] * 5,
        ):
            with self.assertRaises(RuntimeError):
                trial(invalid, "vjp", 5, 1, (0.5,))

    def test_retry_only_missing_marker(self):
        missing = RuntimeError("Missing CUDA profiler start marker")
        other = RuntimeError("invalid graph")
        for outcomes, count in (([missing, [1]], 2), ([missing] * 3, 3), ([other], 1)):
            capture = Mock(side_effect=outcomes)
            module = SimpleNamespace(profile=capture)
            with patch.dict("sys.modules", {"liger.measurement": module}):
                if isinstance(outcomes[-1], RuntimeError):
                    with self.assertRaisesRegex(RuntimeError, str(outcomes[-1])):
                        profile(None, 29)
                else:
                    self.assertEqual(profile(None, 29), [1])
            self.assertEqual(capture.call_count, count)

    @unittest.skipUnless(find_spec("triton"), "needs Triton")
    def test_isolated_worker_only(self):
        from triton.runtime.autotuner import Autotuner

        original = Autotuner.do_bench, Autotuner.check_disk_cache
        invoke = Mock()
        with kernel_timing():
            self.assertIsNot(Autotuner.do_bench, original[0])
            self.assertFalse(Autotuner.check_disk_cache(None, "key", [], invoke))
        invoke.assert_called_once_with()
        self.assertEqual(original, (Autotuner.do_bench, Autotuner.check_disk_cache))
