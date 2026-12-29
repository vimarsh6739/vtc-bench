"""CPU checks for the protocol and the frozen inventory."""

import ast
import re
import tempfile
import unittest
from pathlib import Path

from benchmark import NAME, ROOT, pair, select
from registry import OPS
from compat import PORTS, prepare


class ProtocolTest(unittest.TestCase):
    def test_selection(self):
        self.assertEqual(select(["jagged-reverse"], []), [("jagged-reverse", "default")])
        self.assertEqual(len(select(["all"], [])), len(OPS))
        self.assertRaises(ValueError, select, ["jagged-reverse"], ["unknown"])

    def test_pairing(self):
        fields = dict(
            op="example",
            config="a",
            contract="vjp",
            seed=42,
            dtype="float32",
            inputs="a",
            seeds="b",
            active=["x"],
            layout={},
            outputs={},
        )
        request = dict(pairs=[("example", "a")], mode="backward")
        ref = dict(stack={}, rows=[dict(**fields, median_us={"kernel": 2})])
        vtc = dict(stack={}, rows=[dict(**fields, median_us={"kernel": 3})])
        self.assertEqual(pair(ref, vtc, request)[0]["vtc_over_handwritten"]["kernel"], 1.5)
        vtc["rows"][0]["contract"] = "full-precision-surrogate"
        self.assertRaises(ValueError, pair, ref, vtc, request)
        vtc["rows"][0]["contract"] = "vjp"
        vtc["rows"][0]["inputs"] = "different"
        self.assertRaises(ValueError, pair, ref, vtc, request)

    def test_compatibility(self):
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp)
            records = prepare(ROOT / f"{NAME}-ref", dst, PORTS)
            self.assertEqual(len(records), len(PORTS))
            for record in records:
                text = (dst / "generative_recommenders/ops/triton" / record["file"]).read_text()
                ast.parse(text)
                self.assertNotIn("tl.make_block_ptr(", text)

    def test_inventory(self):
        root = ROOT / f"{NAME}-ref" / "generative_recommenders"
        self.assertTrue(root.exists(), "Initialize the reference submodule")
        found = []
        for path in root.rglob("*.py"):
            source = path.read_text()
            if "triton.jit" in source:
                for node in ast.walk(ast.parse(source)):
                    if isinstance(node, ast.FunctionDef) and any(
                        ast.unparse(d).split("(")[0] == "triton.jit" for d in node.decorator_list
                    ):
                        found.append((node.name, f"{path.relative_to(root)}#L{node.lineno}"))
        doc = Path(__file__).with_name("TRACKING.md").read_text()
        listed = re.findall(
            r"\[`(\w+)`\]\(https://github.com/[^)]+/generative_recommenders/(ops/[^)]+)\)", doc
        )
        self.assertCountEqual(listed, found)
        sources = {(n, url.split("#")[0]) for n, url in found}
        cases = {(s.primal, f"ops/{s.source}") for s in OPS.values()}
        self.assertEqual(len(cases), len(OPS))
        self.assertTrue(cases <= sources)
