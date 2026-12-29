"""Guard NeMo's frozen inventory and its mapping to the generated reverse calls."""

import ast
import re
import subprocess
import unittest
from pathlib import Path

from cases import CONFIGS

HERE = Path(__file__).resolve().parent
REF = HERE.parents[1] / "nemo-ref"
VTC = HERE.parents[1] / "nemo-vtc"
FROZEN = "f7475d248b74d24d84f6304e2ae7d839e979d884"


def inventory(root):
    tracked = subprocess.check_output(["git", "ls-files", "*.py"], cwd=root, text=True).splitlines()
    helpers, entries, copies = set(), set(), set()
    for name in tracked:
        text = (root / name).read_text()
        if "triton" not in text:
            continue
        for node in ast.walk(ast.parse(text)):
            if not isinstance(node, ast.FunctionDef):
                continue
            if not any(ast.unparse(d).startswith("triton.jit") for d in node.decorator_list):
                continue
            key = (name, node.name)
            if name.startswith("tools/easymagpie_vllm_omni_v2/"):
                first = root / name.replace("omni_v2/", "omni_v1/")
                if first.read_bytes() != (root / name).read_bytes():
                    raise AssertionError(f"{name} diverged from the v1 copy")
                copies.add(key)
            elif "tl.program_id(" in ast.unparse(node):
                entries.add(key)
            else:
                helpers.add(key)
    return entries, helpers, copies


@unittest.skipUnless((REF / ".git").exists(), "initialize nemo-ref")
class TestInventory(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.entries, cls.helpers, cls.copies = inventory(REF)
        cls.report = (HERE / "TRACKING.md").read_text()

    def test_frozen_definitions(self):
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REF, text=True).strip()
        self.assertEqual(revision, FROZEN)
        self.assertEqual((len(self.entries), len(self.helpers), len(self.copies)), (39, 32, 6))
        for file, name in self.entries | self.helpers | self.copies:
            self.assertIn(f"`{name}`", self.report, file)

    @unittest.skipUnless((VTC / ".git").exists(), "initialize nemo-vtc")
    def test_all_derivatives_replaced(self):
        removed = set()
        operators = set()
        for line in self.report.splitlines():
            if not line.startswith("| ") or " · " not in line:
                continue
            op, primal, backward, _ = line.strip("| ").split(" | ")
            location, name = re.findall(r"`([^`]+)`", primal)
            file = "nemo/collections/asr/parts/" + location.split(":")[0]
            self.assertIn((file, name), self.entries)
            self.assertNotIn(op, operators)
            operators.add(op)
            # The packed window is also the flipped backward. It must survive.
            removed.update((file, n) for n in re.findall(r"`(_\w+)`", backward))
        self.assertEqual(operators, set(CONFIGS))
        self.assertEqual(len(removed), 15)
        self.assertLessEqual(removed, self.entries)
        integrated, _, _ = inventory(VTC)
        self.assertEqual(integrated, self.entries - removed)


if __name__ == "__main__":
    unittest.main()
