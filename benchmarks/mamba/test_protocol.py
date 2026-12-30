"""Run with python -m unittest discover -s benchmarks/mamba."""

import ast
import io
import json
import re
import sys
import unittest
from concurrent.futures.process import BrokenProcessPool
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

if __package__:
    from . import benchmark
    from .benchmark import dispatch, launch_details, pair
    from .cases import OPERATORS
    from .inventory import audit, audit_api, audit_fork, tuned_primals
else:
    import benchmark
    from benchmark import dispatch, launch_details, pair
    from cases import OPERATORS
    from inventory import audit, audit_api, audit_fork, tuned_primals


class ProtocolTest(unittest.TestCase):
    def test_training_kernel_scopes(self):
        events = ["fill", "fwd", "zero", "grad", "copy", "grad", "reduce"]
        scopes = benchmark.timing_scopes(events, ["grad", "grad"], "fwd")
        self.assertEqual(scopes["gpu_step"], list(range(len(events))))
        self.assertEqual(scopes["forward_triton"], [1])
        self.assertEqual(scopes["backward_triton"], [3, 5])
        self.assertEqual(scopes["training_triton"], [1, 3, 5])
        self.assertEqual(
            benchmark.timing_scopes(events[2:], ["grad", "grad"], None),
            {"gpu_step": list(range(5)), "backward_triton": [1, 3]},
        )
        for bad in (events[2:], events + ["fwd"], events + ["grad"], ["grad", "fwd", "grad"]):
            with self.assertRaises(RuntimeError):
                benchmark.timing_scopes(bad, ["grad", "grad"], "fwd")

    def test_inventory(self):
        self.assertEqual(
            audit(),
            {
                "Training primals": 12,
                "Handwritten reverse definitions": 33,
                "Other launchable definitions": 5,
                "Device helpers": 8,
            },
        )

    def test_preserved_signatures(self):
        self.assertEqual(audit_api(), 203)

    def test_fork_disposition(self):
        self.assertEqual(
            audit_fork(),
            (12, {"Removed": 11, "Retained, bypassed": 18, "TileLang path": 4}),
        )

    def test_reverse_tuning_uses_the_same_primal(self):
        tree = ast.parse(
            "a = triton.autotune(configs=[], key=[])(bmm.fn)\n"
            "b = other.autotune(configs=[])(bmm.fn)\n"
            "c = triton.autotune(configs=[], key=[])(layer_norm.fn.fn)\n"
            "d = triton.autotune(configs=[], key=[])(bmm.different)\n"
        )
        self.assertEqual(tuned_primals(tree), {"a": "bmm", "c": "layer_norm", "d": "bmm.different"})

    def test_training_kernels_are_runnable(self):
        ledger = Path(__file__).with_name("TRACKING.md").read_text()
        training = ledger.split("## Training primals")[1].split("## Handwritten")[0]
        rows = re.findall(r"^\| ([^|]+) \| [^|]+\.py \| `(\w+)` \|", training, re.MULTILINE)
        self.assertEqual(dict(rows), {op: name for op, (name, _) in OPERATORS.items()})
        self.assertTrue(
            all(configs and len(configs) == len(set(configs)) for _, configs in OPERATORS.values())
        )

    @unittest.skipUnless(find_spec("torch"), "needs PyTorch autograd")
    def test_saved_statistics_are_observed_once(self):
        import torch

        class DualOutput(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                ctx.save_for_backward(x.mean(), None)
                return x + 1, x + 2

        a, b = DualOutput.apply(torch.arange(6.0, requires_grad=True))
        (stat,) = benchmark.saved_tensors((a.view(2, 3), b))
        self.assertEqual(stat.item(), 2.5)

    def test_precision_matrix(self):
        for dtype, count, skipped in (
            ("fp32", 25, {"siso"}),
            ("fp16", 21, {"siso", "segsum", "segsum-varlen"}),
            ("bf16", 26, {"segsum", "segsum-varlen"}),
        ):
            argv = ["mamba", "--op", "all", "--config", "all", "--dtype", dtype, "--check-only"]
            with (
                patch.object(sys, "argv", argv),
                patch.object(benchmark, "compare") as compare,
                redirect_stdout(io.StringIO()),
            ):
                benchmark.main()
            compare.assert_called_once()
            selected, flags, reasons = compare.call_args.args
            self.assertEqual(set(reasons), skipped)
            self.assertEqual(len(selected), count)
            self.assertEqual(len(set(selected)), count)
            self.assertEqual({op for op, _ in selected}, set(OPERATORS) - skipped)
            self.assertTrue(flags.check_only)

    def test_triton_only_sweep(self):
        argv = ["mamba", "--op", "all", "--config", "all", "--no-inline-ptx", "--tune-kernels"]
        with patch.object(sys, "argv", argv), patch.object(benchmark, "compare") as compare:
            benchmark.main()
        selected, flags, skipped = compare.call_args.args
        self.assertEqual(set(skipped), {"siso", "angle-dt"})
        self.assertEqual({op for op, _ in selected}, set(OPERATORS) - set(skipped))
        self.assertTrue(flags.tune_kernels)

    def test_large_keeps_the_triton_subset(self):
        argv = ["mamba", "--op", "all", "--config", "all", "--large"]
        with patch.object(sys, "argv", argv), patch.object(benchmark, "compare") as compare:
            benchmark.main()
        selected, flags, skipped = compare.call_args.args
        self.assertTrue(flags.large)
        self.assertEqual(set(skipped), {"siso", "angle-dt"})
        self.assertEqual(len(selected), 22)

    def test_mamba2_shapes(self):
        for dtype in ("bf16", "fp16", "fp32"):
            argv = ["mamba", "--op", "all", "--config", "all", "--mamba2", "--dtype", dtype]
            with patch.object(sys, "argv", argv), patch.object(benchmark, "compare") as compare:
                benchmark.main()
            selected, flags, skipped = compare.call_args.args
            self.assertEqual(flags.shape, "model")
            self.assertEqual(set(skipped), {"angle-dt", "siso", "segsum", "segsum-varlen", "swiglu/tail"})
            self.assertEqual(len(selected), 17)
            self.assertEqual(len(set(selected)), 17)
            self.assertIn(("chunk-state", "tail"), selected)
            self.assertIn(("chunk-scan", "plain"), selected)
            self.assertNotIn(("swiglu", "tail"), selected)

    def test_mamba2_rejects_unsupported_shapes(self):
        for other in (["--large"], ["--op", "segsum"], ["--op", "swiglu", "--config", "tail"]):
            with (
                patch.object(sys, "argv", ["mamba", "--mamba2", *other]),
                patch.object(benchmark, "compare") as compare,
                redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                benchmark.main()
            compare.assert_not_called()

    def test_single_incompatible_precision_is_an_error(self):
        with (
            patch.object(sys, "argv", ["mamba", "--op", "siso", "--dtype", "fp32"]),
            patch.object(benchmark, "compare") as compare,
            redirect_stderr(io.StringIO()),
            self.assertRaises(SystemExit) as error,
        ):
            benchmark.main()
        self.assertEqual(error.exception.code, 2)
        compare.assert_not_called()

    def test_no_fallback(self):
        hand = [{"name": "manual", "phase": "backward"}]
        generated = [{"name": "revdiffeprimal", "phase": "backward"}]
        self.assertEqual(dispatch(hand, ("manual",), False, "primal"), ["manual"])
        self.assertEqual(dispatch(generated, ("manual",), True, "primal"), ["revdiffeprimal"])
        with self.assertRaises(RuntimeError):
            dispatch(generated, ("manual",), True, "different_kernel")
        for kernels in (hand, hand + generated, [], generated * 2):
            with self.assertRaises(RuntimeError):
                dispatch(kernels, ("manual",), True, "primal")
        with self.assertRaises(RuntimeError):
            dispatch(generated, ("manual",), False, "primal")

    def test_training_requires_the_forward_launch(self):
        fwd = [{"name": "primal", "phase": "forward"}]
        rev = [{"name": "revdiffeprimal", "phase": "backward"}]
        self.assertEqual(dispatch(fwd + rev, (), True, "primal", "training"), ["revdiffeprimal"])
        for kernels in (rev, fwd + fwd + rev):
            with self.assertRaises(RuntimeError):
                dispatch(kernels, (), True, "primal", "training")
        with self.assertRaises(RuntimeError):
            dispatch(fwd + rev, (), True, "primal", "backward")

    def test_infinite_bounds_are_valid_json(self):
        src = SimpleNamespace(fn=SimpleNamespace(arg_names=["X", "BLOCK"]), constants={(1,): 128})
        meta = SimpleNamespace(enable_fp_fusion=True)
        kernel = SimpleNamespace(src=src, metadata=meta, asm={"cubin": b"kernel"})
        info = launch_details({"scalars": [1, float("-inf"), float("inf")]}, kernel)
        self.assertTrue(info["enable_fp_fusion"])
        self.assertEqual(info["constexprs"], {"BLOCK": "128"})
        self.assertEqual(json.loads(json.dumps(info, allow_nan=False))["scalars"], [1, "-inf", "inf"])

    def test_worker_crash_retains_results_and_continues(self):
        row = {
            "inputs": "same",
            "active_inputs": ["x"],
            "shapes": {},
            "outputs": {},
            "flags": {},
            "environment": {},
            "errors": {"dx": {"l2": 0.0}},
        }
        with TemporaryDirectory() as folder:
            path = Path(folder) / "run.json"
            args = SimpleNamespace(check_only=True, report=path)
            first, retry, other = [MagicMock() for _ in range(3)]
            first.__enter__.return_value.submit.return_value.result.side_effect = BrokenProcessPool("died")

            def resume():
                partial = json.loads(path.read_text())
                self.assertEqual(partial["status"], "running")
                self.assertEqual(partial["current"], "swiglu/tail/ref")
                self.assertEqual(partial["failures"], ["swiglu/default/ref"])
                return row

            retry.__enter__.return_value.submit.return_value.result.side_effect = resume
            other.__enter__.return_value.submit.return_value.result.return_value = row
            with (
                patch.object(benchmark, "revision", return_value={}),
                patch.object(benchmark, "ProcessPoolExecutor", side_effect=[first, retry, other]),
                redirect_stdout(io.StringIO()),
                redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                benchmark.compare([("swiglu", "default"), ("swiglu", "tail")], args, {})
            final = json.loads(path.read_text())
            self.assertEqual(final["status"], "failed")
            self.assertNotIn("current", final)
            self.assertEqual(final["failures"], ["swiglu/default/ref"])
            self.assertIn("vtc_over_ref", final["results"]["swiglu/tail"])
            self.assertIn("BrokenProcessPool", final["results"]["swiglu/default"]["error_ref"])

    def test_pairing_and_ratio(self):
        ref = {
            "inputs": "same",
            "active_inputs": ["x"],
            "shapes": {},
            "outputs": {},
            "flags": {},
            "environment": {},
            "runs_us": {"gpu_step": [1, 2, 8]},
        }
        vtc = dict(ref, runs_us={"gpu_step": [3, 7, 1]})
        self.assertEqual(pair(ref, vtc)["vtc_over_ref"]["gpu_step"], 1.5)
        for k in ref:
            other = deepcopy(vtc)
            other[k] = {"mismatch": 1}
            with self.assertRaises(ValueError):
                pair(ref, other)


if __name__ == "__main__":
    unittest.main()
