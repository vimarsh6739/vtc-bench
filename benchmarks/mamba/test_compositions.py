"""Exercise wrapper dispatch checks without requiring a GPU."""

import unittest

if __package__:
    from .compositions import check, components
else:
    from compositions import check, components


class WrapperTests(unittest.TestCase):
    def test_siso_launches(self):
        ops = components("test_siso_vjp", {"raw": False})
        a, b = "mamba3_siso_fwd_kernel", "angle_dt_fwd_kernel"
        expected = {a, b, "revdiffe" + a, "revdiffe" + b}
        check(expected, ops)
        with self.assertRaises(AssertionError):
            check(expected | {"mamba3_siso_bwd_kernel_dqkv"}, ops)
        with self.assertRaises(AssertionError):
            check(expected - {"revdiffe" + b}, ops)
        check({a, "revdiffe" + a}, components("test_siso_vjp", {"raw": True}))

    def test_ssd_launches(self):
        ssd = components("test_generated_ssd", {})
        self.assertEqual(len(ssd), 5)
        self.assertEqual(components("test_split_ssd", {"norm": True}) - ssd, {"swiglu", "gated-norm"})
        self.assertEqual(components("test_vtc_chunk_scan", {"mode": "gate"}), {"bmm", "chunk-scan"})
        self.assertEqual(components("test_vtc_chunk_scan", {"mode": "mixed"}), {"chunk-scan"})
