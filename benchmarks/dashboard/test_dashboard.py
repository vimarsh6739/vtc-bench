"""CPU-only tests for the timing, history and publication contracts."""

import json
import math
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from build import build, merge, validate
from collect import QUICK, ROOT, SUITES, check_coverage, command
from reports import checked, point, rows


def record():
    return point("liger", "softmax", "bf16", "kernel", [50, 8, 7], [4, 3, 8], 0.5, ["ref", "inputs"])


def run(order, profile="quick"):
    return {
        "profile": profile,
        "order": order,
        "commit": f"{order:040x}",
        "vtc": "dev1",
        "device": "device",
        "gpu": "GPU",
        "driver": "driver",
        "torch": "torch",
        "cuda": "cuda",
        "triton": "triton",
        "enzyme": "compiler",
        "pins": {"liger-ref": "ref"},
        "date": "2026-01-01",
        "rows": [record()],
        "coverage": {"liger": 1},
        "method": "Test",
    }


class Reports(unittest.TestCase):
    def test_native_ratios_are_not_speedups(self):
        r = record()
        self.assertEqual((r["ref_us"], r["vtc_us"]), (8, 4))
        with self.assertRaises(ValueError):
            point("liger", "test", "", "kernel", [8], [4], 2, "ref")

    def test_fla_milliseconds_and_already_inverted_speedup(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "fla.csv"
            path.write_text("op,shape,ref_ms,vtc_ms,speedup\nl2norm,B8,0.12,0.24,0.5\n")
            (r,) = rows("fla", path)
        self.assertEqual((r["scope"], r["ref_us"], r["vtc_us"]), ("training", 120, 240))

    def test_fla_quick_uses_fresh_validated_backwards_and_keeps_training_separate(self):
        def arm(op, vtc):
            sig = {"inputs": "fixed", "device": "h100", "torch": "pt", "triton": "tr"}
            times = [5, 4, 2] if vtc else [8, 9, 1]
            if op == "based":
                sig.update(op=op, tokens=1024, first_seed=100, seeds=12)
                return {
                    "signature": sig,
                    "runs_us": times * 19,
                    "errors": dict.fromkeys(("out", "dq", "dk", "dv"), 0.001),
                }
            stem = "cross_entropy" if op == "ce" else "grpo"
            sig["kernel"] = f"revdiffe{stem}_fwd_kernel" if vtc else f"{stem}_bwd_kernel"
            return {
                "signature": sig,
                "runs_us": times,
                "relative_l2": 0.001,
                "relative_linf": 0.002,
                "reused": False,
            }

        report = {
            op: {"ref": arm(op, False), "vtc": arm(op, True), "vtc_over_ref": 0.5}
            for op in ("based", "ce", "grpo")
        }
        with TemporaryDirectory() as tmp:
            quick, path = command("fla", True, Path(tmp))
            full, csv = command("fla", False, Path(tmp))
            self.assertNotIn("--full", quick)
            self.assertIn("--full", full)
            self.assertEqual((path.suffix, csv.suffix), (".json", ".csv"))
            path.write_text(json.dumps(report))
            cases = list(rows("fla", path))
            self.assertEqual(check_coverage("fla", True, cases), 3)
            self.assertEqual(
                {r["op"]: r["scope"] for r in cases}, {"based": "backward", "ce": "kernel", "grpo": "kernel"}
            )
            self.assertEqual({(r["ref_us"], r["vtc_us"]) for r in cases}, {(8, 4)})
            with self.assertRaisesRegex(ValueError, "scopes"):
                check_coverage("fla", True, [dict(cases[0], scope="kernel"), *cases[1:]])
            for target, field, value in (
                (report["based"]["ref"]["errors"], "dq", 0.005),
                (report["based"]["vtc"]["signature"], "first_seed", 101),
                (report["ce"]["ref"]["signature"], "kernel", "forward"),
                (report["ce"]["vtc"], "relative_l2", 0.006),
                (report["grpo"]["ref"], "relative_linf", 0.01),
                (report["grpo"]["vtc"], "reused", True),
                (report["grpo"]["vtc"], "runs_us", [4]),
                (report["ce"]["vtc"]["signature"], "inputs", "different"),
                (report["ce"], "vtc_over_ref", 2),
            ):
                with self.subTest(field=field), patch.dict(target, {field: value}):
                    path.write_text(json.dumps(report))
                    with self.assertRaises(ValueError):
                        list(rows("fla", path))

    def test_invalid_samples_including_outliers(self):
        for value in (0, -1, math.inf, math.nan):
            with self.subTest(value=value), self.assertRaises(ValueError):
                point("s", "op", "", "kernel", [value, 2, 2], [1], 0.5, "ref")
        for error in ("reused", "validation_failures", "dirty", "error"):
            with self.subTest(error=error), self.assertRaises(ValueError):
                checked({"errors": {"dx": 0}, error: True})

    def test_joint_and_step_remain_distinct(self):
        def arm(x):
            return {
                "signature": {"dtype": "bf16", "seed": 42, "inputs": "x", "phase": "forward"},
                "commit": "rev",
                "errors": {"dx": 0},
                "runs_us": {"kernel": [x], "gpu_step": [10]},
            }

        report = {"ce": {"ref": arm(8), "vtc": arm(4), "vtc_over_liger": {"kernel": 0.5, "gpu_step": 1}}}
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "liger.json"
            path.write_text(json.dumps(report))
            results = {r["scope"]: r for r in rows("liger", path)}
        self.assertEqual(set(results), {"joint", "gpu_step"})
        self.assertEqual(results["joint"]["vtc_us"], 4)

    def test_jvp_requires_paired_inputs(self):
        sig = {"op": "qgdn-pre", "seed": 42, "inputs": "x", "device": "d", "torch": "t", "triton": "tr"}
        arm = {"errors": {"dy": 0}, "commit": "c", "runs_us": [3]}
        a = dict(arm, signature=dict(sig, arm="ref"))
        b = dict(arm, signature=dict(sig, arm="vtc"))
        report = {"measurements": [a, b], "vtc_over_ref": 1}
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "qgdn-pre.json"
            path.write_text(json.dumps(report))
            self.assertEqual(next(rows("jvp", path.parent))["scope"], "jvp")
            b["signature"]["inputs"] = "y"
            path.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "inputs"):
                list(rows("jvp", path.parent))

    def test_nemo_phase_is_not_an_isolated_kernel(self):
        sig = {"inputs": "x", "protocol": 2, "autotune": False}
        timings = {
            "backward": {"runs_us": {"kernel": [4], "phase": [7]}},
            "forward-backward": {"runs_us": {"phase": [13]}},
        }
        arm = {"errors": {"dx": 0}, "commit": "rev", "signature": sig, "timings": timings}
        ratios = {"backward": {"kernel": 1, "phase": 1}, "forward-backward": {"phase": 1}}
        report = {
            "op": "ctc",
            "config": "fp32",
            "benchmark_dirty": False,
            "diagnostic": False,
            "ref": arm,
            "vtc": arm,
            "vtc_over_ref": ratios,
        }
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "ctc.json"
            path.write_text(json.dumps(report))
            by_scope = {r["scope"]: r["vtc_us"] for r in rows("nemo", path.parent)}
            self.assertEqual(by_scope, {"kernel": 4, "backward": 7, "forward-backward": 13})

    def test_mamba_backward_scopes(self):
        flags = {"op": "bmm", "config": "default", "dtype": "fp32", "phase": "backward"}
        arm = {
            "flags": flags,
            "inputs": "hash",
            "active_inputs": ["b"],
            "shapes": {},
            "outputs": {},
            "environment": {},
            "errors": {"db": 0.0},
            "runs_us": {"backward_triton": [2], "gpu_step": [5]},
        }
        row = {
            "ref": dict(arm, commit="a"),
            "vtc": dict(arm, commit="b"),
            "vtc_over_ref": {"backward_triton": 1, "gpu_step": 1},
        }
        report = {
            "protocol": 1,
            "status": "complete",
            "failures": [],
            "check_only": False,
            "benchmark": {"dirty": False},
            "results": {"bmm/default": row},
            "checkouts": {k: {"commit": row[k]["commit"], "dirty": False} for k in ("ref", "vtc")},
        }
        with TemporaryDirectory() as tmp:
            cmd, path = command("mamba", False, Path(tmp))
            self.assertEqual(cmd[-4:], ["--op", "all", "--report", str(path)])
            path.write_text(json.dumps(report))
            self.assertEqual(
                {r["scope"]: r["ref_us"] for r in rows("mamba", path)}, {"backward_triton": 2, "gpu_step": 5}
            )
            row["vtc"]["inputs"] = "other"
            path.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "inputs"):
                list(rows("mamba", path))
            report["check_only"] = True
            path.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "timing report"):
                list(rows("mamba", path))

    def test_flaggems_kernel_scopes(self):
        cmd, _ = command("flaggems", False, Path("out"))
        self.assertIn("--kernel-only", cmd)

        def entry(phase):
            name = phase + "_kernels"
            arm = dict(
                inputs="x", seed=42, dtype="fp32", config="tail", phase=phase,
                commit="a", errors={"dx": 0}, kernel_only=True, timing_mode="cuda_graph",
                kernel_scope=True, derivative=["one"], recomputation=[],
            )
            return {
                "ref": dict(arm, runs_us={name: [4]}),
                "vtc": dict(arm, runs_us={name: [2]}),
                "vtc_over_ref": {name: 0.5},
            }

        cases = {op: entry("backward") for op in ("single", "multiple", "replay", "extra")}
        cases["multiple"]["ref"]["derivative"] = ["first", "second"]
        cases["replay"]["vtc"]["recomputation"] = ["primal"]
        cases["extra"]["vtc"]["kernel_scope"] = False
        cases["joint"] = entry("forward_backward")
        cases["jvp"] = entry("forward_jvp")
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "flaggems.json"
            path.write_text(json.dumps({"results": cases}))
            actual = {r["op"]: r["scope"] for r in rows("flaggems", path)}
            self.assertEqual(actual, {
                "single": "kernel", "multiple": "backward_triton", "replay": "backward_triton",
                "extra": "backward_triton", "joint": "joint", "jvp": "joint_jvp",
            })
            cases["single"]["vtc"]["runs_us"]["gpu_step"] = [20]
            path.write_text(json.dumps({"results": cases}))
            with self.assertRaisesRegex(ValueError, "kernel-only"):
                list(rows("flaggems", path))

    def test_every_registered_suite_has_a_plan(self):
        for suite in SUITES:
            cmd, path = command(suite, False, Path("out"))
            self.assertIn(str(path), cmd)
            self.assertNotIn("--check-only", cmd)
            if suite in ("jvp", "liger"):
                self.assertIn("--retime", cmd)
        for suite, names in QUICK.items():
            cmd, _ = command(suite, True, Path("out"))
            self.assertNotIn("all", cmd)
            self.assertTrue(set(names) <= set(cmd))

    def test_quick_coverage(self):
        with self.assertRaises(ValueError):
            check_coverage("liger", True, [record()])
        self.assertEqual(check_coverage("jvp", True, [dict(record(), op="qgdn-pre", scope="jvp")]), 1)

    def test_require_every_quick_timing_even_when_all_operators_are_present(self):
        cases = {
            "liger": ["kernel", "gpu_step"],
            "nemo": ["kernel", "backward", "forward-backward"],
        }
        for suite, scopes in cases.items():
            timings = [
                dict(record(), suite=suite, op=op, scope=scope) for op in QUICK[suite] for scope in scopes
            ]
            self.assertEqual(check_coverage(suite, True, timings), len(QUICK[suite]))
            for bad in (
                timings[1:],
                timings[:-1],
                timings + [timings[0]],
                [dict(timings[0], config="other"), *timings[1:]],
            ):
                with self.subTest(suite=suite), self.assertRaisesRegex(ValueError, "scopes"):
                    check_coverage(suite, True, bad)

    def test_entry_point_needs_no_gpu_to_inspect_plan(self):
        cmd = [sys.executable, "benchmarks/dashboard/collect.py", "full", "--plan"]
        result = subprocess.check_output(cmd, cwd=ROOT, text=True)
        self.assertEqual(len(result.splitlines()), len(SUITES))


class Publication(unittest.TestCase):
    def test_refresh_reuses_existing_measurements(self):
        with TemporaryDirectory() as tmp:
            dest = Path(tmp)
            with self.assertRaisesRegex(ValueError, "state.json"):
                build(dest, [], False)
            build(dest, [run(3), run(1, "full")], False)
            state = (dest / "state.json").read_bytes()
            page = (dest / "index.html").read_bytes()
            (dest / "index.html").unlink()
            build(dest, [], False)
            self.assertEqual((dest / "state.json").read_bytes(), state)
            self.assertEqual((dest / "index.html").read_bytes(), page)

    def test_retry_and_out_of_order_full_sweep(self):
        first, last, recent = run(1, "full"), run(3, "full"), run(4)
        retry = dict(recent, date="2026-02-01")
        self.assertEqual(merge([last, recent, first, retry]), [retry, last])
        self.assertEqual(len(merge([run(i) for i in range(60)])), 50)

    def test_compiler_change_at_same_benchmark_revision(self):
        base = run(1)
        other = dict(base, enzyme="new compiler")
        self.assertEqual(len(merge([base, other])), 2)

    def test_invalid_and_partial_results(self):
        for bad in ([], [record(), record()], [dict(record(), ref_us=math.nan)]):
            with self.assertRaises(ValueError):
                validate(dict(run(2), rows=bad))
        with self.assertRaises(ValueError):
            validate(dict(run(2, "full"), coverage={"liger": 2}))

    def test_offline_data_escaping_and_failed_export(self):
        with TemporaryDirectory() as tmp:
            dest = Path(tmp)
            build(dest, [dict(run(1), note="</script><script>bad()</script>")], False)
            page = (dest / "index.html").read_text()
            self.assertNotIn("/*RUNS*/", page)
            self.assertNotIn("<script>bad()", page)
            self.assertIn(r"\u003c/script>", page)
            with patch("build.render_png", side_effect=RuntimeError), self.assertRaises(RuntimeError):
                build(dest, [run(2, "full")], True)
            self.assertEqual((dest / "index.html").read_text(), page)
            self.assertEqual(len(json.loads((dest / "state.json").read_text())), 1)


if __name__ == "__main__":
    unittest.main()
