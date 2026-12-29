"""The embedded MIMO checks can signal numerical failure without raising."""

import io
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace

if __package__:
    from .upstream import check_mimo
else:
    from upstream import check_mimo


class EmbeddedTests(unittest.TestCase):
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
