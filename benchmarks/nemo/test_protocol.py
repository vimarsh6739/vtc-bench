"""Exercise measurement safeguards on CPU without a compiler or GPU."""

import contextlib
import io
import unittest
from types import SimpleNamespace

import torch

from benchmark import compare
from measurement import after_marker, check, fingerprint, replay_times, validate_launches


class TestProtocol(unittest.TestCase):
    def test_tf32_relu_probe(self):
        from repro.tf32_relu import preactivation, truncate

        # The center tap is just above the threshold in FP32 and just
        # below it after truncation. Only the first row is valid.
        x = torch.full((1, 1, 5, 3), 1 + 2**-12)
        w = torch.zeros(1, 1, 3, 3)
        w[:, :, 1, 1] = 1
        tensors = dict(mel=x, lengths=torch.tensor([1]), conv_weight=w, conv_bias=torch.tensor([-1 - 2**-13]))
        exact = preactivation(tensors)
        low = preactivation(dict(tensors, mel=truncate(x)))
        self.assertTrue(torch.all(exact[:, :, 0] == 2**-13))
        self.assertTrue(torch.all(low[:, :, 0] == -(2**-13)))
        self.assertFalse(torch.count_nonzero(exact[:, :, 1:]))
        self.assertFalse(torch.count_nonzero(low[:, :, 1:]))

    def test_profiler_boundary(self):
        spin = SimpleNamespace(name="at::cuda::spin_kernel(long)")
        fill = SimpleNamespace(name="fill")
        kernel = SimpleNamespace(name="revdiffe")
        for count in (1, 32):
            self.assertEqual(after_marker([spin] * count + [fill, kernel]), [fill, kernel])
        for bad in ([], [spin], [fill, kernel], [kernel, spin, kernel]):
            with self.assertRaises(RuntimeError):
                after_marker(bad)

    def test_replay_event_positions(self):
        def event(name, start, length):
            interval = SimpleNamespace(start=start, end=start + length, elapsed_us=lambda: length)
            return SimpleNamespace(name=name, time_range=interval)

        # Two launches share a name. The first one can outlast the last
        # event, and the sum of their medians is not the phase median.
        events = []
        for duration in (200, 12, 10, 11, 200):
            events.extend([event("copy", 0, 1), event("dot", 2, duration), event("dot", 5, 3)])
        pattern = ["copy", "dot", "dot"]
        self.assertEqual(replay_times(events, pattern, 5, 1, 3), (13, [1, 11, 3]))
        events[-1].name = "changed"
        with self.assertRaisesRegex(RuntimeError, "launch sequence"):
            replay_times(events, pattern, 5, 1, 3)

    def test_check_all_outputs(self):
        ref = torch.ones(16, dtype=torch.float64)
        expected = {"y": ref, "dx": ref}
        self.assertEqual(check(expected, expected, "fp32")["dx"]["l2"], 0)
        for bad in (
            {"y": ref},
            {"y": ref, "dx": ref[:-1]},
            {"y": ref, "dx": ref * float("nan")},
            {"y": ref, "dx": ref + 1e-4},
        ):
            with self.assertRaises(AssertionError):
                check(bad, expected, "fp32")

    def test_missing_lattice_scores(self):
        ref = torch.tensor([-torch.inf, -1.0, -2.0], dtype=torch.float64)
        expected = {"target": ref}
        self.assertEqual(check(expected, expected, "fp32")["target"]["l2"], 0)
        for bad in (
            [0, -1, -2],
            [-torch.inf, -torch.inf, -2],
            [-torch.inf, torch.nan, -2],
            [-torch.inf, -1, -3],
        ):
            with self.assertRaises(AssertionError):
                check({"target": torch.tensor(bad)}, expected, "fp32")
        with self.assertRaises(AssertionError):
            check({"d_hidden": ref}, {"d_hidden": ref}, "fp32")

    def test_fingerprint(self):
        x = torch.ones(2, 2)
        self.assertEqual(fingerprint([x]), fingerprint([x.clone()]))
        self.assertNotEqual(fingerprint([x]), fingerprint([x.t()]))
        self.assertNotEqual(fingerprint([x, x]), fingerprint([x, x + 1]))

    def test_detect_fallback(self):
        case = SimpleNamespace(primal="primal", backward=("manual",))
        launches = {"forward": [{"name": "primal"}], "backward": [{"name": "manual"}]}
        validate_launches(case, launches, False)
        with self.assertRaises(RuntimeError):
            validate_launches(case, launches, True)
        launches["backward"] = [{"name": "revdiffeprimal"}]
        validate_launches(case, launches, True)
        with self.assertRaises(RuntimeError):
            validate_launches(case, launches, False)

    def test_ordered_reverse_dispatch(self):
        case = SimpleNamespace(primal="_attn", reverse_count=lambda: 2)
        launches = {"forward": [{"name": "_attn"}], "backward": [{"name": "revdiffe_attn"}] * 2}
        validate_launches(case, launches, True)
        launches["backward"].pop()
        with self.assertRaises(RuntimeError):
            validate_launches(case, launches, True)
        launches["backward"].append({"name": "revdiffe_attn_other"})
        with self.assertRaises(RuntimeError):
            validate_launches(case, launches, True)

    def test_same_inputs_and_ratio_direction(self):
        def arm(times, seed=0):
            return {"signature": {"seed": seed}, "timings": {"backward": {"runs_us": {"phase": times}}}}

        with self.assertRaises(ValueError):
            compare(arm([1]), arm([1], seed=1))
        with contextlib.redirect_stdout(io.StringIO()):
            result = compare(arm([9, 2, 1]), arm([3, 10, 4]))
        self.assertEqual(result, {"backward": {"phase": 2}})

    def test_multi_kernel_ratio_is_only_for_the_phase(self):
        ref = {"signature": {}, "timings": {"backward": {"runs_us": {"phase": [6]}}}}
        vtc = {"signature": {}, "timings": {"backward": {"runs_us": {"phase": [3], "kernel": [2]}}}}
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(compare(ref, vtc), {"backward": {"phase": 0.5}})
        with self.assertRaises(ValueError):
            compare(ref, {"signature": {}, "timings": {}})


if __name__ == "__main__":
    unittest.main()
