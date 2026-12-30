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


def primal_name(node):
    # Some bindings peel off the forward autotuner or heuristic wrappers.
    while isinstance(node, ast.Attribute) and node.attr == "fn":
        node = node.value
    return ast.unparse(node)


def tuned_primals(tree):
    """Resolve only module-level aliases built by triton.autotune(...)(jit)."""
    aliases = {}
    for stmt in tree.body:
        if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1:
            continue
        call = stmt.value
        if (
            isinstance(stmt.targets[0], ast.Name)
            and isinstance(call, ast.Call)
            and isinstance(call.func, ast.Call)
            and ast.unparse(call.func.func) == "triton.autotune"
            and len(call.args) == 1
            and not call.keywords
        ):
            aliases[stmt.targets[0].id] = primal_name(call.args[0])
    return aliases


def audit_fork():
    """Use (path, name) as the identity, including both identically named norms."""
    here = Path(__file__).resolve().parent
    root = here.parents[1] / "mamba-vtc" / "mamba_ssm/ops/triton"
    ledger = (here / "TRACKING.md").read_text()
    primals = ledger.split("## Training primals")[1].split("## Handwritten")[0]
    expected = set(re.findall(r"^\| [^|]+ \| ([^|]+\.py) \| `(\w+)` \|", primals, re.MULTILINE))
    manual = ledger.split("## Handwritten reverse definitions")[1].split("## Other launchable")[0]
    disposition = re.findall(
        r"^\| [^|]+ \| ([^|]+\.py) \| `(\w+)` \| (Removed|Retained, bypassed|TileLang path) \|",
        manual,
        re.MULTILINE,
    )
    defined, differentiated = set(), set()
    for path in root.rglob("*.py"):
        module = str(path.relative_to(root))
        tree = ast.parse(path.read_text())
        aliases = tuned_primals(tree)
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                defined.add((module, node.name))
            if isinstance(node, ast.Call) and ast.unparse(node.func) == "vtc.autodiff":
                if not any(k.arg == "fast_math" and ast.unparse(k.value) == "True" for k in node.keywords):
                    raise RuntimeError(f"Missing fast_math in {path}:{node.lineno}")
                bound = primal_name(node.args[0])
                differentiated.add((module, aliases.get(bound, bound)))
    if differentiated != expected or not expected <= defined:
        raise RuntimeError(
            f"Unbound {expected - differentiated} or missing {expected - defined}, extra {differentiated - expected}"
        )
    if len(disposition) != len(re.findall(r"^\| [^|]+ \| [^|]+\.py \|", manual, re.MULTILINE)):
        raise RuntimeError("Unrecognized fork status in the manual reverse table")
    for module, name, status in disposition:
        if ((module, name) in defined) == (status == "Removed"):
            raise RuntimeError(f"{module}::{name} does not match {status}")
    return len(differentiated), dict(Counter(x[2] for x in disposition))


if __name__ == "__main__":
    for category, count in audit().items():
        print(count, category)
    print("Python signatures preserved", audit_api())
    print("Fork", audit_fork())
