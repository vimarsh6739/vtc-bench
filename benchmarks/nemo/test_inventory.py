"""Guard the inventory against missed launches, helper drift, and duplicate codec copies."""

import ast
import subprocess
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
REF = HERE.parents[1] / "nemo-ref"


@unittest.skipUnless((REF / ".git").exists(), "initialize nemo-ref")
class TestInventory(unittest.TestCase):
    def test_frozen_definitions(self):
        tracked = subprocess.check_output(["git", "ls-files", "*.py"], cwd=REF, text=True).splitlines()
        report = (HERE / "TRACKING.md").read_text()
        helpers, entries, copies = [], [], []
        for name in tracked:
            text = (REF / name).read_text()
            if "triton" not in text:
                continue
            for node in ast.walk(ast.parse(text)):
                if not isinstance(node, ast.FunctionDef):
                    continue
                if not any(ast.unparse(d).startswith("triton.jit") for d in node.decorator_list):
                    continue
                self.assertIn(f"`{node.name}`", report, name)
                if name.startswith("tools/easymagpie_vllm_omni_v2/"):
                    first = REF / name.replace("omni_v2/", "omni_v1/")
                    self.assertEqual(first.read_bytes(), (REF / name).read_bytes())
                    copies.append(node.name)
                elif "tl.program_id(" in ast.unparse(node):
                    entries.append((name, node.name))
                else:
                    helpers.append((name, node.name))
        self.assertEqual((len(entries), len(helpers), len(copies)), (39, 32, 6))


if __name__ == "__main__":
    unittest.main()
