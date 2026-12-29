"""Join manual review and verified launch evidence to every source definition.

Only integrations.csv proves a launch. A 'family' or 'unique' link indicates
one or more possible comparators in related files, never a dispatch guarantee.
"""

import argparse
from collections import Counter, defaultdict
import csv
import io
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
CANDIDATES = {"single", "multiple", "independent", "selection"}
COLUMNS = (
    "definition scope kind role route status link counterparts cases blocker".split()
)
REASONS = {
    "single": "Check launch, activities and independent math",
    "multiple": "Account for the complete launch chain",
    "independent": "Standalone derivative has a different input or output contract",
    "selection": "Check ties, saved indices and exact subgradient semantics",
    "surrogate": "Prescribed surrogate differs from the mathematical derivative",
    "stage": "Part of a larger algorithm, isolate the intermediate and cotangent",
    "auxiliary": "Preparation, statistics or postprocessing",
    "derivative": "Manual derivative, no further derivative identified",
    "host": "Check for an equivalent handwritten Triton comparator",
    "factorization": "Implicit derivative through a solver or factorization",
    "specialized": "Verify specialization and backend dispatch",
    "helper": "Device subroutine without a standalone comparison",
    "complex": "Complex or conjugate gradient contract",
    "discrete": "Discrete inputs or outputs",
    "random": "Replay the exact random state and masks",
    "inplace": "In-place or aliasing semantics need review",
    "unpaired": "No paired derivative identified by source review",
    "backend": "Requires the matching backend and dispatch",
    "outside": "Outside the Python operator package",
    "gluon": "Gluon frontend",
    "emitted": "Runtime kernel mapped to a template site",
}


def read(name):
    with (HERE / name).open(newline="") as f:
        return list(csv.DictReader(f))


def family(path):
    return re.sub(r"_(backward|bwd|jvp)(?:_.*)?$", "", path.removesuffix(".py"))


def source_rows():
    """Link a checked runtime entry to its generator, once across all ranks."""
    sites = {(s["path"], s["line"], s["generator"]) for s in read("templates.csv")}
    emitted = read("emitted.csv")
    keys = [(s["path"], s["line"], s["generator"]) for s in emitted]
    if len(keys) != len(set(keys)) or not set(keys) <= sites:
        raise ValueError("Unknown or duplicate generator site")
    return read("sources.csv") + [dict(s, kind="emitted") for s in emitted]


def host_callbacks():
    """Explicit callers with no Triton launch, such as an identity VJP."""
    return {
        c
        for r in read("reviews.csv")
        for c in r["counterparts"].split("|")
        if c.startswith("@")
    }


def join():
    sources = source_rows()
    index = {
        f"{s['path'].removeprefix('src/flag_gems/')}:{s['line']}:{s['name']}": s
        for s in sources
    }
    reviews = read("reviews.csv")
    review = {r["definition"]: r for r in reviews}
    if len(index) != len(sources) or len(reviews) != len(review):
        raise ValueError("Duplicate definition")
    if review.keys() - index.keys():
        raise ValueError("Unknown reviewed source")
    reports = read("blockers.csv")
    blocked = {r["definition"]: r for r in reports}
    if len(reports) != len(blocked) or blocked.keys() - review.keys():
        raise ValueError("Unknown or repeated blocked definition")
    cases = defaultdict(list)
    verified = defaultdict(set)
    used = defaultdict(set)
    possible = defaultdict(set)
    for key, source in index.items():
        if source["role"] in ("backward", "jvp"):
            possible[family(source["path"])].add(key)
    for entry in read("integrations.csv"):
        for primal in entry["primal"].split("|"):
            cases[primal].append(entry["op"])
            for derivative in entry["handwritten"].split("|"):
                verified[primal].add(derivative)
                used[derivative].add(entry["op"])
    if verified.keys() - index.keys() or used.keys() - index.keys() - host_callbacks():
        raise ValueError("Unknown comparison source")
    if blocked.keys() & verified.keys():
        raise ValueError("Reclassify or remove resolved blockers")
    for key, s in index.items():
        scope, kind, role = s["scope"], s["kind"], s["role"]
        r = review.get(key)
        note = ""
        related = possible[family(s["path"])] - {key}
        if r:
            route = r["route"]
            note = r["note"]
            links = r["counterparts"].split("|") if r["counterparts"] else []
            link = r["link"]
            if any(c not in index and not c.startswith("@") for c in links):
                raise ValueError(f"Unknown counterpart of {key}")
            if route == "derivative":
                role = "backward"
        else:
            route = "unpaired"
            if not s["path"].startswith("src/flag_gems/"):
                route = "outside"
            elif kind == "emitted":
                route = "emitted"
            elif kind == "gluon":
                route = "gluon"
            elif kind == "helper":
                route = "helper"
            elif scope not in ("generic", "nvidia"):
                route = "backend"
            elif role in ("backward", "jvp"):
                route = "derivative"
            links = sorted(related) if role == "forward" else []
            link = "family" if links else "none"
        if key in verified:
            status = "validated"
            links, link = sorted(verified[key]), "observed"
            blocker = ""
        elif key in blocked:
            status = "blocked"
            blocker = blocked[key]["observed"]
        elif key in used and route not in CANDIDATES:
            status = "comparator"
            blocker = ""
        else:
            status = "candidate" if route in CANDIDATES else "separate"
            blocker = note or REASONS[route]
        yield dict(
            zip(
                COLUMNS,
                (
                    key,
                    scope,
                    kind,
                    role,
                    route,
                    status,
                    link,
                    "|".join(links),
                    "|".join(sorted(set(cases[key]) | used[key])),
                    blocker,
                ),
            )
        )


def render(rows):
    f = io.StringIO()
    writer = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return f.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    rows = list(join())
    path = HERE / "coverage.csv"
    if args.check:
        if render(rows) != path.read_text():
            raise SystemExit("Stale coverage.csv")
    else:
        path.write_text(render(rows))
    for status in ("validated", "blocked", "candidate", "comparator", "separate"):
        counts = Counter(row["route"] for row in rows if row["status"] == status)
        print(status, counts.total(), dict(sorted(counts.items())))
