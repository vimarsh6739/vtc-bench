"""Check aggregation of the JSON output without a compiler or GPU."""

import json
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from summarize import summarize


def comparison(a, b):
    sig = {
        "op": "ctc",
        "config": "fp32",
        "seed": 42,
        "vtc": "before",
        "enzyme_ad": "one",
        "device": "gpu0",
        "build": {"sha256": {"vtc": "a", "enzyme": "b", "triton": "t"}},
    }

    def arm(value):
        return {
            "commit": "one",
            "dirty": False,
            "signature": sig,
            "errors": {"grad": {"l2": 0}},
            "tuning": {},
            "launches": {"backward": [{"cubin_sha256": "kernel", "warps": 4}]},
            "timings": {"backward": {"groups": 3, "runs_us": {"phase": [value] * 3}}},
        }

    return {
        "benchmark_commit": "runner",
        "benchmark_dirty": False,
        "diagnostic": False,
        "op": "ctc",
        "config": "fp32",
        "seed": 42,
        "ref": arm(a),
        "vtc": arm(b),
        "vtc_over_ref": {"backward": {"phase": b / a}},
    }


class TestSummary(unittest.TestCase):
    def runfile(self, row):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        (Path(tmp.name) / "data.json").write_text(json.dumps(row))
        return tmp.name

    def test_paired_median(self):
        original = self.runfile(comparison(1, 4))
        repeat = self.runfile(comparison(2, 2))
        new = comparison(2, 1)
        new["vtc"]["commit"] = "two"
        for arm in ("ref", "vtc"):
            new[arm]["signature"]["vtc"] = "after"
            new[arm]["launches"]["backward"][0]["cubin_sha256"] = "other"
        old, current = summarize([["old", original, repeat], ["new", self.runfile(new)]])
        self.assertEqual((old["ref_us"], old["vtc_us"], old["vtc_over_ref"]), (1.5, 3, 2.5))
        self.assertEqual(current["vtc_over_ref"], 0.5)
        self.assertEqual(current["scope"], "phase")

    def test_event_durations(self):
        row = comparison(3, 5)
        for side in ("ref", "vtc"):
            row[side]["launches"]["backward"][0]["name"] = "dot"
        a = row["ref"]["timings"]["backward"]
        a.update(events=["dot"], event_runs_us=[[2], [3], [4]])
        b = row["vtc"]["timings"]["backward"]
        b.update(events=["Memcpy DtoD", "dot", "Memcpy DtoD"], event_runs_us=[[1, 3, 1], [1, 4, 2], [2, 2, 3]])
        first = self.runfile(row)
        b["event_runs_us"] = [[1, 5, 2]] * 3
        both = [["release", first, self.runfile(row)]]
        self.assertEqual(next(summarize(both))["vtc_over_ref"], 5 / 3)
        events = list(summarize(both, events=True))
        self.assertEqual([e["arm"] for e in events], ["ref", "vtc", "vtc", "vtc"])
        self.assertEqual([e["index"] for e in events], [0, 0, 1, 2])
        self.assertEqual([e["kind"] for e in events], ["triton", "copy", "triton", "copy"])
        self.assertEqual([e["event_us"] for e in events], [3, 1, 4, 2])
        b["events"][0] = "Memset"
        with self.assertRaisesRegex(ValueError, "sequence changed"):
            list(summarize([["test", first, self.runfile(row)]], events=True))
        b["event_runs_us"][0][0] = -1
        with self.assertRaisesRegex(ValueError, "Invalid event duration"):
            list(summarize([["test", self.runfile(row)]], events=True))
        b["event_runs_us"] = [[1, 1]]
        with self.assertRaisesRegex(ValueError, "Mismatched event counts"):
            list(summarize([["test", self.runfile(row)]], events=True))
        with self.assertRaisesRegex(ValueError, "Missing event durations"):
            list(summarize([["test", self.runfile(comparison(1, 2))]], events=True))

    def test_mismatched_controls(self):
        row = comparison(1, 2)
        original = self.runfile(row)
        for key in ("device", "inputs", "precision"):
            changed = deepcopy(row)
            changed["ref"]["signature"][key] = "other"
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "Control differs"):
                list(summarize([["before", original], ["after", self.runfile(changed)]]))
        row["vtc"]["launches"]["backward"][0]["warps"] = 8
        with self.assertRaisesRegex(ValueError, "differ across repeats"):
            list(summarize([["test", original, self.runfile(row)]]))

    def test_invalid_ratios_and_incomplete_results(self):
        row = comparison(1, 2)
        row["vtc_over_ref"]["backward"]["phase"] = 0.5
        with self.assertRaisesRegex(ValueError, "Invalid timing"):
            list(summarize([["test", self.runfile(row)]]))
        del row["vtc_over_ref"]
        with self.assertRaisesRegex(ValueError, "successful timed comparison"):
            list(summarize([["test", self.runfile(row)]]))


if __name__ == "__main__":
    unittest.main()
