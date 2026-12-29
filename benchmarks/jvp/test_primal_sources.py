"""Check that specializing away the analytical JVP preserves upstream code."""

import ast
from copy import deepcopy
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[2]
KERNELS = (
    ("rcm", "rcm/utils/flash_attention_jvp_triton.py", "_attn_fwd", "tQ"),
    ("rcm", "rcm/utils/flash_attention_jvp_triton.py", "_attn_fwd_magi", "tQ"),
    ("tvm", "jvp_utils/ryu_triton.py", "_flash_attention_jvp_multihead_kernel", "T_Q"),
    ("DrainSinkhorn", "src/drainsinkhorn/_geometry_jvp_triton.py", "_jvp_update", "TX"),
    ("DrainSinkhorn", "src/drainsinkhorn/_geometry_jvp_triton.py", "_jvp_transport", "TX"),
)


def definition(path, name):
    module = ast.parse(path.read_text(), filename=str(path))
    return next(fn for fn in module.body if isinstance(fn, ast.FunctionDef) and fn.name == name)


def specialize(fn, pointer, analytical):
    """Inline only the fork's null-pointer tests. Leave every other node intact."""

    class Inline(ast.NodeTransformer):
        def visit_If(self, node):
            if ast.unparse(node.test) == f"{pointer} is not None":
                return node.body if analytical else node.orelse
            return self.generic_visit(node)

    return Inline().visit(deepcopy(fn))


def calls(fn, name):
    return sum(isinstance(n, ast.Call) and ast.unparse(n.func) == name for n in ast.walk(fn))


class PrimalSources(unittest.TestCase):
    def test_guards_only(self):
        for repo, file, name, pointer in KERNELS:
            with self.subTest(kernel=name):
                ref = definition(ROOT / f"{repo}-ref" / file, name)
                fork = definition(ROOT / f"{repo}-vtc" / file, name)
                # Catches changes to tiling, arithmetic, masks, stores and order.
                self.assertEqual(ast.dump(ref), ast.dump(specialize(fork, pointer, True)))
                primal = specialize(fork, pointer, False)
                directions = {
                    "tQ",
                    "tK",
                    "tV",
                    "tO",
                    "T_Q",
                    "T_K",
                    "T_V",
                    "T_Y",
                    "MU",
                    "TX",
                    "TY",
                    "TA",
                    "TE",
                    "TF",
                    "TG",
                    "TOTHER",
                    "TOUT",
                    "TANGENT",
                }
                self.assertFalse({n.id for n in ast.walk(primal) if isinstance(n, ast.Name)} & directions)
                # Static source sites, not a claim about emitted instructions or runtime.
                if repo in {"rcm", "tvm"}:
                    self.assertEqual(calls(ref, "tl.dot"), 6)
                    self.assertEqual(calls(primal, "tl.dot"), 2)
                else:
                    self.assertEqual(calls(primal, "tl.store"), 1)


if __name__ == "__main__":
    unittest.main()
