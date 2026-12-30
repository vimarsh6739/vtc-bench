"""Compare two revisions of the VTC integration from matched benchmark reports."""

import argparse
import csv
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from statistics import median
import sys

from benchmark import pair
from summarize import validate_outputs


@dataclass
class Series:
    controls: tuple
    ref_schedules: set = field(default_factory=set)
    ref_binaries: set = field(default_factory=set)
    vtc_schedules: set = field(default_factory=set)
    trials: list = field(default_factory=list)


def schedule(launches):
    # The ELF debug info can embed checkout paths. Track binary identity
    # separately from the tiling, resources and launch dimensions.
    return json.dumps([{k: v for k, v in op.items() if k != "cubin"} for op in launches], sort_keys=True)


def times(row):
    result = {}
    for scope, runs in row["runs_us"].items():
        if len(runs) != 3 or not all(math.isfinite(t) and t > 0 for t in runs):
            raise ValueError(f"Invalid {scope} trials")
        result[scope] = median(runs)
    if not result or result != row["median_us"]:
        raise ValueError("Timing summary differs from the recorded trials")
    return result


def collect(paths):
    cases = {}
    revision = None
    seen = set()
    for path in paths:
        data = json.loads(path.read_text())
        if data["schema"] != 1 or data["benchmark_dirty"] or not data["passed"]:
            raise ValueError(f"{path} needs a clean successful run")
        request = data["request"]
        if request["mode"] not in ("backward", "step"):
            raise ValueError(f"{path} needs a timed run")
        ref, vtc = data["ref"], data["vtc"]
        for name in ("ref", "vtc"):
            arm = data[name]
            if arm["arm"] != name or arm["dirty"] or arm["commit"] != data["submodule_pins"][name]:
                raise ValueError(f"{path} differs from its pins")
        if any(build.get("dirty") for build in vtc["stack"].get("builds", {}).values()):
            raise ValueError(f"{path} used a modified package")
        snapshot = data["benchmark_commit"], vtc["commit"]
        if revision and snapshot != revision:
            raise ValueError("A series must use a single revision")
        revision = snapshot
        identity = data["timestamp"], snapshot
        if identity in seen:
            raise ValueError(f"Repeated report {path}")
        seen.add(identity)
        comparisons = pair(ref, vtc, request)
        if comparisons != data["comparisons"] or not all(c["passed"] for c in comparisons):
            raise ValueError(f"{path} contains inconsistent pairs")
        if len({tuple(k) for k in request["pairs"]}) != len(comparisons):
            raise ValueError(f"{path} repeats a case")
        for a, b in zip(ref["rows"], vtc["rows"], strict=True):
            for row in (a, b):
                validate_outputs(row, request, row["active"])
                kernel = request["mode"] == "backward" and row["single_backward"]
                if ("kernel" in row["runs_us"]) != kernel:
                    raise ValueError(f"{path} has an inconsistent kernel timing scope")
            key = a["op"], a["config"], a["dtype"], request["mode"]
            control = (
                ref["commit"],
                ref["stack"],
                ref["compatibility_ports"],
                a["single_backward"],
                request["repetitions"],
                a["timer"],
                a.get("dispatch"),
                *(a[k] for k in ("seed", "inputs", "seeds", "active", "layout", "outputs", "contract")),
            )
            entry = cases.setdefault(key, Series(control))
            if entry.controls != control:
                raise ValueError(f"{key} changed controls within a series")
            mode = request["mode"]
            launches = [op for op in a["launches"] if mode == "step" or op["phase"] == "backward"]
            entry.ref_schedules.add(schedule(launches))
            entry.ref_binaries.add(tuple(op["cubin"] for op in launches))
            entry.vtc_schedules.add(
                schedule(op for op in b["launches"] if mode == "step" or op["phase"] == "backward")
            )
            entry.trials.append((times(a), times(b)))
    if not cases:
        raise ValueError("No timed cases")
    return revision, cases


def compare(before, after):
    old, baseline = collect(before)
    new, updated = collect(after)
    if baseline.keys() != updated.keys():
        raise ValueError("Expected the same cases in each series")
    for key in sorted(baseline):
        a, b = baseline[key], updated[key]
        scopes = a.trials[0][0].keys()
        if any(t.keys() != scopes for entry in (a, b) for r in entry.trials for t in r):
            raise ValueError(f"{key} changed timing scopes. Run both revisions with the same timer.")
        if a.controls != b.controls or len(a.trials) != len(b.trials):
            raise ValueError(f"{key} changed inputs, stack, timer or repetitions")
        for scope in sorted(scopes):
            # The primary comparison is direct before/after VTC time. Show
            # both paired baselines to make reference tuning changes visible.
            old_ref, old_vtc, new_ref, new_vtc = (
                median(run[arm][scope] for run in entry.trials) for entry in (a, b) for arm in (0, 1)
            )
            row = dict(zip(("op", "config", "dtype", "mode"), key, strict=True))
            row.update(
                scope=scope,
                runs=len(a.trials),
                ref_before_us=old_ref,
                vtc_before_us=old_vtc,
                ref_after_us=new_ref,
                vtc_after_us=new_vtc,
                speedup=old_vtc / new_vtc,
                saved_us=old_vtc - new_vtc,
                vtc_over_ref=new_vtc / new_ref,
                same_reference_schedule=len(a.ref_schedules | b.ref_schedules) == 1,
                same_reference_binary=len(a.ref_binaries | b.ref_binaries) == 1,
                stable_vtc_schedules=len(a.vtc_schedules) == len(b.vtc_schedules) == 1,
                before_benchmark=old[0],
                after_benchmark=new[0],
                before_fork=old[1],
                after_fork=new[1],
            )
            yield {k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, nargs="+", required=True)
    parser.add_argument("--after", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    rows = list(compare(args.before, args.after))
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
