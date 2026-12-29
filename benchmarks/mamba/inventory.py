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


if __name__ == "__main__":
    for category, count in audit().items():
        print(count, category)
