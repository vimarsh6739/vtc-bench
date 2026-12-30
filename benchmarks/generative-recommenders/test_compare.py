"""CPU checks for the before/after comparison of matched suites."""

import json
from pathlib import Path
import tempfile
import unittest

from benchmark import pair
from compare import compare


class CompareTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.before = self.report("before", 8)

    def report(
        self, name, duration, *, ref="upstream", grid=1, inputs="x", dirty=False, mode="backward", trial=1
    ):
        request = dict(
            pairs=[["example", "default"]], mode=mode, repetitions=17, seed=42, dtype="float32"
        )
        data = dict(
            schema=1,
            timestamp=f"{name}-{trial}",
            benchmark_commit=name,
            benchmark_dirty=dirty,
            submodule_pins=dict(ref=ref, vtc=name),
            passed=True,
            request=request,
        )
        for arm, elapsed in (("ref", 2), ("vtc", duration)):
            row = dict(
                op="example",
                config="default",
                contract="vjp",
                single_backward=True,
                seed=42,
                dtype="float32",
                inputs=inputs,
                seeds="dy",
                active=["x"],
                layout={},
                outputs={"y0": {}, "d_x": {}},
                errors={key: dict(l2=0, linf=0, limits=[0, 0]) for key in ("y0", "d_x")},
                timer="cuda-graph-profiler",
                launches=[dict(cubin=arm, phase="backward", grid=[grid])],
                median_us={"graph": elapsed + 1, "kernel": elapsed},
                runs_us={"graph": [elapsed + 1] * 3, "kernel": [elapsed, elapsed + 1, elapsed - 1]},
            )
            if mode == "step":
                del row["median_us"]["kernel"], row["runs_us"]["kernel"]
            data[arm] = dict(
                arm=arm,
                stack={},
                compatibility_ports=[],
                commit=data["submodule_pins"][arm],
                dirty=False,
                rows=[row],
            )
        data["comparisons"] = pair(data["ref"], data["vtc"], request)
        path = self.root / data["timestamp"]
        path.write_text(json.dumps(data))
        return path

    def test_scopes(self):
        graph, kernel = compare([self.before], [self.report("after", 4, grid=2)])
        self.assertEqual((graph["scope"], graph["speedup"]), ("graph", 1.8))
        self.assertEqual((kernel["scope"], kernel["speedup"]), ("kernel", 2))
        self.assertEqual(kernel["vtc_over_ref"], 2)
        self.assertFalse(kernel["same_reference_schedule"])
        self.assertTrue(kernel["same_reference_binary"])

    def test_step_medians(self):
        old = [self.report("old", t, mode="step", trial=i) for i, t in enumerate([4, 8, 100])]
        new = [self.report("new", t, mode="step", trial=i) for i, t in enumerate([5, 2, 3])]
        (result,) = compare(old, new)
        self.assertEqual((result["mode"], result["scope"], result["runs"]), ("step", "graph", 3))
        self.assertEqual(result["saved_us"], 5)
        self.assertEqual(result["speedup"], 2.25)
        with self.assertRaises(ValueError):
            list(compare(old, new[:2]))

    def test_controls(self):
        for changes in (dict(dirty=True), dict(inputs="z"), dict(ref="wrong")):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                list(compare([self.before], [self.report("after", 4, **changes)]))
        with self.assertRaisesRegex(ValueError, "Repeated report"):
            list(compare([self.before, self.before], [self.report("after", 4)]))

    def test_graph_and_kernel_reports_do_not_mix(self):
        path = self.report("kernel-only", 4)
        data = json.loads(path.read_text())
        for arm in ("ref", "vtc"):
            row = data[arm]["rows"][0]
            row["timer"] = "cuda-graph-kernel-events"
            del row["median_us"]["graph"], row["runs_us"]["graph"]
        data["comparisons"] = pair(data["ref"], data["vtc"], data["request"])
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "changed timing scopes"):
            list(compare([self.before], [path]))

    def test_invalid_gradient(self):
        path = self.report("after", 4)
        data = json.loads(path.read_text())
        data["vtc"]["rows"][0]["errors"]["d_x"]["linf"] = 1
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "d_x linf"):
            list(compare([self.before], [path]))

    def test_trials(self):
        path = self.report("after", 4)
        data = json.loads(path.read_text())
        data["vtc"]["rows"][0]["runs_us"]["kernel"] = [1, 1, 1]
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "summary"):
            list(compare([self.before], [path]))
