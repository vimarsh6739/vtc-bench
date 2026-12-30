"""One entry per primal at the archived IntelLabs revision. No GPU imports."""

import ast
import json
import re
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = "c94411fe522b03c08f3490aaad8651e912bd86b0"
ORDINALS = "zeroth first second third fourth fifth sixth seventh eighth ninth tenth".split()


@dataclass(frozen=True)
class Case:
    family: str
    order: int

    @property
    def name(self):
        return f"{self.family}-{self.order}"

    @property
    def module(self):
        if self.family == "direct":
            return f"direct.y_{self.order}"
        return "direct.special" if self.family == "fused" else "triton_kernels"

    @property
    def stem(self):
        prefix = {"direct": "", "fused": "joint_", "cumulative": "_triton_"}[self.family]
        return f"{prefix}{ORDINALS[self.order]}_order"

    @property
    def control(self):
        return self.name in ("direct-0", "cumulative-1")

    @property
    def width(self):
        if self.family == "direct":
            return 2 * self.order + 1
        return (self.order + 1) ** 2 - int(self.family == "cumulative")

    @property
    def block(self):
        return 256 if self.family == "cumulative" else 64


CASES = {
    case.name: case
    for case in (
        *(Case("direct", n) for n in range(11)),
        Case("fused", 2),
        *(Case("cumulative", n) for n in range(1, 5)),
    )
}


def definitions(checkout):
    """Include scripts, test code and notebook code cells, not just the package."""
    kernels = {}
    for path in checkout.rglob("*.py"):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef):
                continue
            decorators = [d.func if isinstance(d, ast.Call) else d for d in node.decorator_list]
            if not any(ast.unparse(d).split(".")[-1] == "jit" for d in decorators):
                continue
            key = (path.relative_to(checkout).as_posix(), node.name)
            if key in kernels:
                raise ValueError(f"Duplicate Triton definition {key}")
            kernels[key] = node
    for path in checkout.rglob("*.ipynb"):
        for cell in json.loads(path.read_text())["cells"]:
            if cell["cell_type"] == "code" and re.search(r"@(?:\w+\.)?jit\b", "".join(cell["source"])):
                raise ValueError(f"Review additional JIT code in {path}")
    return kernels


def inventory():
    """Fail on new definitions, a residual handwritten VJP or an unexplained primal change."""
    reference = definitions(ROOT / "equitriton-ref")
    generated = definitions(ROOT / "equitriton-vtc")
    forwards = set()
    backwards = set()
    for case in CASES.values():
        path = "src/equitriton/sph_harm/" + case.module.replace(".", "/") + ".py"
        forwards.add((path, case.stem + "_fwd"))
        if case.name != "cumulative-1":
            backwards.add((path, case.stem + "_bwd"))
    if len(forwards) != len(CASES) or len(backwards) != len(CASES) - 1:
        raise ValueError("Duplicate inventory entries")
    for actual, expected in [(reference, forwards | backwards), (generated, forwards)]:
        if actual.keys() != expected:
            raise ValueError(f"Unexpected or missing JIT definitions: {actual.keys() ^ expected}")
    for key in forwards:
        source = reference[key]
        if key[1] == "eighth_order_fwd":
            # The frozen kernel duplicates y**7 instead of forming y**8 in Y08.
            expr = "VAR11 = VAR15 * VAR16"
            code = ast.unparse(source)
            if code.count(expr) != 1:
                raise ValueError("Review the order-eight correction")
            source = ast.parse(code.replace(expr, "VAR11 = VAR15 * VAR15")).body[0]
        if key[1] in {f"{ordinal}_order_fwd" for ordinal in ORDINALS[4:]}:
            # The fork forms high powers in at least FP32. Match the precise
            # guard, casts and position, retaining the full comparison below.
            index, = (i for i, stmt in enumerate(source.body) if ast.unparse(stmt).startswith("z = tl.load("))
            promotion = ast.parse(
                "if x.dtype == tl.float16 or x.dtype == tl.bfloat16:\n"
                "    x, y, z = x.to(tl.float32), y.to(tl.float32), z.to(tl.float32)"
            )
            source.body.insert(index + 1, promotion.body[0])
        if ast.dump(source) != ast.dump(generated[key]):
            raise ValueError(f"Unexpected primal edit in {key}")
    return len(reference), len(forwards), len(backwards)
