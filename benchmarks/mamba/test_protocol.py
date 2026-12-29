"""Run with python -m unittest discover -s benchmarks/mamba."""

import unittest
from copy import deepcopy

if __package__:
    from .benchmark import dispatch, pair
    from .inventory import audit
else:
    from benchmark import dispatch, pair
    from inventory import audit


class ProtocolTest(unittest.TestCase):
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

    def test_no_fallback(self):
        hand = [{"name": "manual", "phase": "backward"}]
        generated = [{"name": "revdiffeprimal", "phase": "backward"}]
        self.assertEqual(dispatch(hand, ("manual",), False), ["manual"])
        self.assertEqual(dispatch(generated, ("manual",), True), ["revdiffeprimal"])
        for kernels in (hand, hand + generated, [], generated * 2):
            with self.assertRaises(RuntimeError):
                dispatch(kernels, ("manual",), True)
        with self.assertRaises(RuntimeError):
            dispatch(generated, ("manual",), False)

    def test_pairing_and_ratio(self):
        ref = {
            "inputs": "same",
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
