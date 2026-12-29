"""Cross-check the ledger against all Triton definitions in the frozen checkout."""

import ast
import re
from collections import Counter
from pathlib import Path


def audit():
    here = Path(__file__).resolve().parent
    root = here.parents[1] / "mamba-ref"
    actual = Counter()
    for path in root.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.FunctionDef) and any(
                ast.unparse(d).split("(")[0] == "triton.jit" for d in node.decorator_list
            ):
                key = str(path.relative_to(root / "mamba_ssm/ops/triton")), node.name
                actual[key] += 1

    ledger = (here / "TRACKING.md").read_text()
    counts = {}
    listed = Counter()
    for part in ledger.split("\n## ")[1:]:
        rows = re.findall(r"^\| [^|]+ \| ([^|]+\.py) \| `(\w+)` \|", part, re.MULTILINE)
        if rows:
            counts[part.splitlines()[0]] = len(rows)
            listed.update(rows)
    if actual != listed:
        raise RuntimeError(f"Missing {actual - listed}, stale {listed - actual}")
    return counts


def public_signatures(root):
    """Compare ordinary Python call sites separately from private launchers and JIT functions."""
    signatures = Counter()

    def record(module, function, owner=""):
        if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return
        if function.name.startswith("_") and function.name != "__init__":
            return
        if any(ast.unparse(d).split("(")[0] == "triton.jit" for d in function.decorator_list):
            return
        signatures[module, owner + function.name, ast.unparse(function.args)] += 1

    for path in (root / "mamba_ssm").rglob("*.py"):
        module = str(path.relative_to(root))
        for node in ast.parse(path.read_text()).body:
            record(module, node)
            if isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
                for child in node.body:
                    record(module, child, node.name + ".")
    return signatures


def audit_api():
    root = Path(__file__).resolve().parents[2]
    original = public_signatures(root / "mamba-ref")
    current = public_signatures(root / "mamba-vtc")
    if not original or original - current:
        raise RuntimeError(f"Missing or changed Mamba Python signatures: {original - current}")
    return original.total()


if __name__ == "__main__":
    for category, count in audit().items():
        print(count, category)
    print("Python signatures preserved", audit_api())
