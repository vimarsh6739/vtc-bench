"""Check aggregation of the JSON output without a compiler or GPU."""

import csv
import json
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from summarize import summarize
from summarize_counters import METRICS
from summarize_counters import summarize as summarize_counts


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

    def test_profile_matches_the_timed_launch(self):
        pair = comparison(1, 2)
        pair["vtc"]["signature"].update(capability=[12, 0], limits=[1e-6, 1e-5])
        pair["vtc"]["launches"]["backward"][0].update(name="dot", grid=[9], spills=3)
        pair["vtc"]["errors"]["grad"].update(linf=0)
        timings = self.runfile(pair)
        case = deepcopy(pair["vtc"])
        case.update(checkout="vtc", profiled=["dot"])
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        prefix = Path(tmp.name) / "profile"
        series = [["matched", str(prefix), timings]]

        def report():
            profile = {"benchmark_commit": "runner", "cases": [case]}
            prefix.with_suffix(".json").write_text(json.dumps(profile))
            return list(summarize_counts(series))

        def capture(grid="(9, 1, 1)", extra=False):
            with prefix.with_suffix(".csv").open("w") as f:
                f.write("==PROF== Connected\n")
                writer = csv.writer(f, quoting=csv.QUOTE_ALL)
                writer.writerow(
                    ["ID", "Kernel Name", "Grid Size", "Block Size", "CC", *[m for m, _ in METRICS.values()]]
                )
                writer.writerow([""] * 5 + [unit for _, unit in METRICS.values()])
                writer.writerow([0, "void at::_scatter_gather_elementwise_kernel<float>"])
                writer.writerow([1, "dot", grid, "(128, 1, 1)", "12.0", "1,234", 0, 10.5, 30, 1, 2, 3, 4, 5, 6])
                if extra:
                    writer.writerow([2, "dot"])

        capture()
        [data] = report()
        self.assertEqual((data["kernel"], data["warp_instructions"], data["static_spills"]), ("dot", 1234, 3))
        self.assertEqual((data["local_sectors"], data["atomic_sectors"]), (3, 11))
        capture(extra=True)
        with self.assertRaisesRegex(ValueError, "Unexpected launches"):
            report()
        capture(grid="(1, 9, 1)")
        with self.assertRaisesRegex(ValueError, "dispatch differs"):
            report()
        capture()
        case["errors"]["grad"]["l2"] = 1e-5
        with self.assertRaisesRegex(ValueError, "failed FP64"):
            report()
        case["errors"]["grad"]["l2"] = 0
        case["launches"]["backward"][0]["cubin_sha256"] = "different"
        with self.assertRaisesRegex(ValueError, "does not match timed"):
            report()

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
