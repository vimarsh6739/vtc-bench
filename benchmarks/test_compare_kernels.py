"""Checks for aggregation of independent runs of a matched kernel suite."""

import unittest

if __package__:
    from .compare_kernels import compare
else:
    from compare_kernels import compare


def report(ref, vtc, *, mamba=True, version="1", fingerprint="input-seed"):
    def entry(t):
        packages = {"vtc": version, "enzyme-ad": version}
        samples = [t, t, t * 5]
        if mamba:
            return {
                "zero_seed_checked": True,
                "replay_checked": True,
                "inputs": fingerprint,
                "environment": {
                    "device": "one",
                    "compiler": {
                        "sha256": {"ptxas": "ptxas", "triton": "triton", "vtc": version, "enzyme": version}
                    },
                    **packages,
                },
                "flags": {"op": "bmm", "phase": "backward", "seed": 42},
                "runs_us": {"backward_triton": samples, "gpu_step": [100, 90, 91]},
            }
        return {
            "zero_seed_checked": True,
            "passed": True,
            "inputs_sha256": fingerprint,
            "environment": {"uuid": "one", "packages": packages},
            "runs_us": samples,
        }

    info = {
        "check_only": False,
        "checkouts": {
            "ref": {"commit": "frozen", "dirty": False},
            "vtc": {"commit": version, "dirty": False},
        },
    }
    pair = {"ref": entry(ref), "vtc": entry(vtc)}
    if mamba:
        pair["vtc_over_ref"] = {"backward_triton": vtc / ref}
        return {**info, "status": "complete", "failures": [], "results": {"bmm": pair}}
    pair.update(scope="single_triton_kernel", phase="backward_only", control=False, vtc_over_ref=vtc / ref)
    return {
        **info,
        "suite": "equitriton",
        "passed": True,
        "shape": [4099, 3],
        "dtype": "fp64",
        "seed": 42,
        "schedule": "tuned",
        "mode": "ReverseModeCombined",
        "fast_math": True,
        "cases": {"direct-0": {"control": True}, "fused-2": pair},
    }


class CompareTests(unittest.TestCase):
    def test_reject_different_fusion_settings(self):
        for mamba in (True, False):
            baseline = report(2, 4, mamba=mamba)
            changed = report(2, 3, mamba=mamba)
            for enabled, run in ((False, baseline), (True, changed)):
                case = run["results"]["bmm"] if mamba else run["cases"]["fused-2"]
                for arm in ("ref", "vtc"):
                    compiler = case[arm]["environment"].setdefault("compiler", {})
                    compiler["fp_fusion"] = {"allowed": enabled, "default": enabled}
            with self.assertRaises(ValueError):
                compare([baseline], [changed])
            with self.assertRaises(ValueError):
                compare([baseline], [baseline, changed])

    def test_kernel_medians_and_single_kernel_scope(self):
        for mamba in (True, False):
            before = [report(2, 4, mamba=mamba)]
            after = [report(r, v, mamba=mamba, version="2") for r, v in [(3, 2), (2, 9), (2, 1)]]
            (row,) = compare(before, after)
            self.assertEqual(row["before_ratio"], 2)
            self.assertEqual(row["after_ratio"], 1)
            self.assertEqual(row["vtc_speedup"], 2)
            self.assertEqual(row["after_ratio_min"], 0.5)
            self.assertEqual(row["after_ratio_max"], 4.5)

    def test_reject_invalid_or_unmatched_reports(self):
        baseline = [report(2, 4)]
        for key, value in (
            ("inputs", "other input"),
            ("zero_seed_checked", False),
            ("replay_checked", False),
            ("runs_us", {"backward_triton": [0, 1, 2]}),
            ("runs_us", {"backward_triton": [1, 1, 1]}),
        ):
            bad = report(2, 4)
            bad["results"]["bmm"]["ref"][key] = value
            with self.assertRaises(ValueError):
                compare(baseline, [bad])
        for samples in ([report(2, 4, fingerprint="other")], [*baseline, report(2, 4, version="2")]):
            with self.assertRaises(ValueError):
                compare(baseline, samples)

    def test_reject_failed_or_changed_schedules(self):
        baseline = [report(2, 4, mamba=False)]
        for key, value in (("passed", False), ("schedule", "original"), ("check_only", True)):
            with self.assertRaises(ValueError):
                compare(baseline, [{**baseline[0], key: value}])

    def test_binary_provenance(self):
        baseline = report(2, 4)
        for name in ("ptxas", "triton", "vtc", "enzyme"):
            changed = report(2, 4)
            for arm in ("ref", "vtc"):
                changed["results"]["bmm"][arm]["environment"]["compiler"]["sha256"][name] = "changed"
            with self.assertRaises(ValueError):
                compare([baseline], [baseline, changed])
            if name in ("triton", "ptxas"):
                with self.assertRaises(ValueError):
                    compare([baseline], [changed])
            else:
                compare([baseline], [changed])
