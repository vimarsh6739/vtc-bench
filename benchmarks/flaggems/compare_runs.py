"""Compare validated FlagGems --kernel-only reports before and after a change."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import geometric_mean, median

if __package__:
    from .benchmark import compare
    from .dispatch import manifest, verify_dispatch
    from .measurement import launch_indices
else:
    from benchmark import compare
    from dispatch import manifest, verify_dispatch
    from measurement import launch_indices


def workload(row):
    fixed = (
        "op",
        "config",
        "dtype",
        "seed",
        "phase",
        "inputs",
        "active",
        "shapes",
        "types",
        "timing_mode",
        "device",
        "replays",
    )
    settings = {
        k: v for k, v in row["software"].items() if k not in ("vtc", "compiler")
    }
    return tuple(row[k] for k in fixed), row.get("cotangent_scale"), settings


def timing(row, entry, arm):
    if (
        row["arm"] != arm
        or row["dirty"]
        or not row["commit"]
        or not row.get("kernel_only")
        or not row.get("errors")
    ):
        raise ValueError(f"{entry['op']}: expected a clean, validated kernel-only run")
    verify_dispatch(entry, row)
    if row["phase"] == "backward":
        head = row["preprocess"] + row["recomputation"]
        targets = row["derivative"]
        indices = launch_indices(row["events"], head + targets + row["postprocess"])
        indices = indices[len(head) : len(head) + len(targets)]
    else:
        targets = row["joint"]
        indices = launch_indices(row["events"], targets)
    trials = row["runs_us"][row["phase"] + "_kernels"]
    launches = row["launch_runs_us"]
    if (
        not targets
        or row["event_indices"] != indices
        or len(trials) != 3
        or len(launches) != 3
        or not all(0 < t < math.inf for t in trials)
        or any(
            len(seq) != len(indices) or not all(0 < t < math.inf for t in seq)
            for seq in launches
        )
        or (len(indices) == 1 and [s[0] for s in launches] != trials)
    ):
        raise ValueError(f"{entry['op']}: invalid trial data or event attribution")
    return median(trials)


def scope_of(pair):
    if pair["ref"]["phase"] != "backward":
        return pair["ref"]["phase"]
    for arm in ("ref", "vtc"):
        row = pair[arm]
        if (
            not row["kernel_scope"]
            or len(row["derivative"]) != 1
            or row["recomputation"]
        ):
            return "multiple"
    return "single"


def read(reports):
    """Group only exact repeats, without mixing builds or changing workloads."""
    ledger = manifest()
    fixed, builds, times = {}, set(), defaultdict(list)
    for report in reports:
        if report["skipped"] or not report["results"]:
            raise ValueError("Expected a nonempty selection without skipped entries")
        for op, pair in report["results"].items():
            if not pair.get("vtc_over_ref"):
                raise ValueError(f"{op}: missing paired kernel timing")
            ref, vtc = pair["ref"], pair["vtc"]
            observed = compare(ref, vtc, verbose=False)
            if observed != pair["vtc_over_ref"]:
                raise ValueError(f"{op}: inconsistent time ratio")
            values = [timing(pair[arm], ledger[op], arm) for arm in ("ref", "vtc")]
            key = (ref["config"], op, ref["dtype"], ref["seed"])
            stamp = (ref["commit"], workload(ref), scope_of(pair))
            if fixed.setdefault(key, stamp) != stamp:
                raise ValueError(f"{op}: mismatch among repeated workloads")
            software = vtc["software"]
            builds.add(
                (ref["commit"], vtc["commit"], software["vtc"], software["compiler"])
            )
            times[key].append(values)
    if len(builds) != 1:
        raise ValueError("Expected a single build per selection")
    return fixed, times


def ratio(a, b):
    return 1.0 if math.isclose(a, b, rel_tol=0, abs_tol=1e-9) else a / b


def compare_runs(before, after):
    initial, old = read(before)
    final, new = read(after)
    if initial != final:
        raise ValueError(
            "Mismatched workloads, GPU, timing scopes or reference revisions"
        )
    rows = []
    for key in sorted(old):
        cfg, op, dtype, seed = key
        row = dict(config=cfg, op=op, dtype=dtype, seed=seed, scope=initial[key][-1])
        for label, runs in (("before", old[key]), ("after", new[key])):
            hand, vtc = map(median, zip(*runs, strict=True))
            row[label + "_runs"] = len(runs)
            row[label + "_hand_us"] = round(hand, 6)
            row[label + "_vtc_us"] = round(vtc, 6)
            row[label + "_ratio"] = round(ratio(vtc, hand), 8)
        a, b = row["before_vtc_us"], row["after_vtc_us"]
        row["vtc_speedup"] = round(ratio(a, b), 8)
        row["saved_us"] = round(a - b, 6)
        rows.append(row)
    return sorted(rows, key=lambda r: -r["saved_us"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", nargs="+", type=Path, required=True)
    parser.add_argument("--after", nargs="+", type=Path, required=True)
    parser.add_argument("--csv", type=Path, required=True)
    args = parser.parse_args()

    def load(paths):
        if len({p.resolve() for p in paths}) != len(paths):
            parser.error("Repeated input file in a selection")
        return [json.loads(p.read_text()) for p in paths]

    rows = compare_runs(load(args.before), load(args.after))
    with args.csv.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for cfg, scope in sorted({(r["config"], r["scope"]) for r in rows}):
        group = [r for r in rows if (r["config"], r["scope"]) == (cfg, scope)]
        gains = [r["vtc_speedup"] for r in group]
        print(
            f"{cfg} {scope} n={len(group)}, median VTC speedup {median(gains):.3f}x, geometric mean {geometric_mean(gains):.3f}x"
        )


if __name__ == "__main__":
    main()
