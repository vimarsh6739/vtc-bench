"""The embedded MIMO checks can signal numerical failure without raising."""

import io
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import Mock

if __package__:
    from .upstream import check_mimo, check_step
else:
    from upstream import check_mimo, check_step


class EmbeddedTests(unittest.TestCase):
    def test_decode_metric_runs_on_host_with_original_arguments(self):
        ker, ref = Mock(), Mock()
        original = Mock(return_value=0.05)

        def step():
            error = globals()["relative_error"](ker, ref, name="state", angle=True)
            self.assertLess(error, 0.05)

        tests = {"test_mamba3_siso_step": step, "relative_error": original}
        with self.assertRaises(AssertionError):
            check_step(tests)
        original.assert_called_once_with(ker.cpu.return_value, ref.cpu.return_value, name="state", angle=True)

    def test_each_result_is_checked(self):
        names = (
            "test_dacs_segsum_correctness",
            "test_bwd_ddt_fused_correctness",
            "test_dacs_segsum_correctness_varlen",
            "test_bwd_dadt_fused_varlen_correctness",
        )
        observed = []

        def fake(name, success):
            def run():
                observed.append(name)
                return success

            run.__name__ = name
            return run

        for failed in (*names, None):
            ops = SimpleNamespace(**{name: fake(name, name != failed) for name in names})
            observed.clear()
            with self.subTest(failed=failed), redirect_stdout(io.StringIO()):
                if failed:
                    with self.assertRaisesRegex(AssertionError, failed):
                        check_mimo(ops)
                else:
                    check_mimo(ops)
                    self.assertCountEqual(observed, names)
