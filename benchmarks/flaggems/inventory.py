"""Rebuild the definition index from the frozen Git tree without importing FlagGems."""

import argparse
import ast
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
import re
import subprocess

HERE = Path(__file__).resolve().parent
REF = HERE.parents[1] / "flaggems-ref"
REV = "eac28f87909f6412523c8d78fed3888f9e035b56"
JIT = {"triton.jit", "_triton.jit", "tr.jit", "lib.triton.jit", "gluon.jit", "_kx2_jit"}
# Back substitution and the no_grad variants of CTC are primal computations.
DERIVATIVE = re.compile(
    r"backward(?!_substitution)|(?:^|_)(?:bwd|vjp|jvp|(?<!no_)grad|dgrad|wgrad|gradinput|gradweight|dswiglu|dgeglu|dreglu)(?:_|$)"
)
STORES = {
    "store",
    "atomic_add",
    "atomic_xchg",
    "atomic_max",
    "atomic_min",
    "atomic_or",
    "atomic_and",
    "atomic_cas",
}


def scope(path):
    if not path.startswith("src/"):
        return path.split("/")[0]
    if "/backend/_" in path:
        return path.split("/backend/_")[1].split("/")[0]
    return "generic"


def symbol(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""


def scan(path):
    src = (REF / path).read_text()
    if "jit" not in src:
        return [], []
    tree = ast.parse(src, path)
    funcs = sorted(
        (n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)),
        key=lambda n: n.lineno,
    )
    launched, calls, kernels, generators = set(), defaultdict(set), [], []
    for fn in funcs:
        decorators = {
            ast.unparse(d.func if isinstance(d, ast.Call) else d)
            for d in fn.decorator_list
        }
        jit = bool(decorators & JIT)
        # The generic Hygon wrapper re-JITs an existing decorated function.
        # Kunlunxin decorates this *undecorated* function in two version branches.
        if (
            path.endswith("/_kunlunxin/ops/_validate_sparse_bsc_tensor_args.py")
            and fn.name == "_bsc_content_tile_body"
        ):
            jit = True
        features = set()
        for n in ast.walk(fn):
            if isinstance(n, ast.Call):
                if isinstance(n.func, ast.Subscript):
                    launched.add(symbol(n.func.value))
                features.add(symbol(n.func))
            if not jit and isinstance(n, ast.Name):
                calls[n.id].add(fn.name)
            if (
                isinstance(n, ast.Constant)
                and isinstance(n.value, str)
                and "@triton.jit" in n.value
            ):
                if n.value.strip().startswith("@triton.jit") or re.search(
                    r"(?m)^\s*@triton\.jit", n.value
                ):
                    generators.append((path, n.lineno, fn.name))
        if jit:
            kernels.append((fn, decorators, features))
    rows = []
    for fn, dec, features in kernels:
        name = fn.name
        if any(d.endswith("pointwise_dynamic") for d in dec):
            kind = "pointwise"
        elif (
            name in launched
            or "libentry" in dec
            or features & STORES
            or "program_id" in features
        ):
            kind = "entry"
        else:
            kind = "helper"
        if "gluon.jit" in dec:
            kind = "gluon"
        users = calls[name]
        role = "forward"
        if "jvp" in name or "jvp" in path:
            role = "jvp"
        elif DERIVATIVE.search(name) or DERIVATIVE.search(Path(path).stem):
            role = "backward"
        elif users and all(DERIVATIVE.search(user) for user in users):
            role = "backward"
        if kind == "helper":
            role = "device"
        rows.append(
            (path, fn.lineno, name, scope(path), kind, role, "|".join(sorted(users)))
        )
    return rows, sorted(set(generators))


def write(path, header, rows):
    with path.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header.split())
        writer.writerows(rows)


def build(args):
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=REF, text=True
    ).strip()
    if revision != REV:
        raise ValueError(f"Expected frozen reference {REV}, found {revision}")
    subprocess.run(
        ["git", "diff", "--exit-code", "HEAD", "--", "*.py"], cwd=REF, check=True
    )
    files = subprocess.check_output(
        ["git", "ls-files", "*.py"], cwd=REF, text=True
    ).splitlines()
    rows, templates = [], []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for entries, generated in pool.map(scan, files, chunksize=12):
            rows.extend(entries)
            templates.extend(generated)
    print(
        f"{len(files)} Python files, {len(rows)} definitions, {len(templates)} template sites"
    )
    print(Counter(row[4] for row in rows))
    print(Counter(row[3] for row in rows))
    args.output.mkdir(parents=True, exist_ok=True)
    write(args.output / "sources.csv", "path line name scope kind role callers", rows)
    write(args.output / "templates.csv", "path line generator", templates)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--output", type=Path, default=HERE)
    build(parser.parse_args())
