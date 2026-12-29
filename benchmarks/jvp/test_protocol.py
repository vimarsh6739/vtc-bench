"""CPU tests for correctness checks and the paired timing cache."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import torch

from benchmark import report
from common import Case


class Protocol(unittest.TestCase):
    def test_each_output_must_match_the_oracle(self):
        ref = torch.tensor([1 / 3], dtype=torch.float64)
        case = Case((), lambda: None, {"y": ref.float(), "dy": ref.float()}, {"y": ref, "dy": ref})
        self.assertGreater(case.check()["dy"]["l2"], 0)
        for bad in (float("nan"), 0.0):
            case.outputs["dy"].fill_(bad)
            with self.assertRaisesRegex(AssertionError, "dy"):
                case.check()
        del case.outputs["dy"]
        with self.assertRaises(ValueError):
            case.check()

    def test_identical_inputs_and_fixed_schedule(self):
        signature = dict(inputs="a", device=1, torch="v", triton="v", grid=[4], warps=4, stages=2)
        ref = dict(signature=signature)
        for key in signature:
            vtc = dict(signature={**signature, key: None})
            with self.assertRaisesRegex(RuntimeError, key):
                report("wan-self", None, [], ref, vtc, True, False)
        vtc = dict(signature={**signature, "warps": 8})
        report("wan-self", None, [], ref, vtc, True, True)

    def test_retiming_keeps_other_binaries(self):
        def row(code, us):
            signature = dict(
                inputs="a", device=1, torch="v", triton="v", grid=[4], warps=4, stages=2, code=code
            )
            return dict(signature=signature, runs_us=[us], reused=False)

        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            path = Path(folder) / "case.json"
            old = [row("previous", 2), row("same", 4)]
            report("qgdn-pre", path, old, row("same", 5), row("generated", 6), False, False)
            saved = json.loads(path.read_text())
            self.assertEqual(saved["vtc_over_ref"], 1.2)
            self.assertEqual(saved["measurements"], [old[0], row("same", 5), row("generated", 6)])


if __name__ == "__main__":
    unittest.main()
