"""Compare repeated Mamba or EquiTriton kernel reports, one workload set at a time."""

import argparse
import csv
import json
import math
from copy import deepcopy
from pathlib import Path
from statistics import geometric_mean, median

SCOPES = ("backward_triton", "forward_triton", "training_triton")


def checked_times(case, pair, mamba, scope):
    """Use only validated pairs and recompute the ratio from the requested timing scope."""
    if "vtc_over_ref" not in pair:
        raise ValueError(f"{case} has no validated timing pair")
    medians = []
    for arm in ("ref", "vtc"):
        entry = pair[arm]
        if not entry["zero_seed_checked"]:
            raise ValueError(f"{case} lacks a zero-seed check")
        times = entry["runs_us"]
        if mamba:
            if not entry["replay_checked"]:
                raise ValueError(f"{case} lacks a replay check")
            if scope not in times:
                raise ValueError(f"{case} lacks a {scope} measurement")
            times = times[scope]
        elif not entry["passed"]:
            raise ValueError(f"{case} failed correctness")
        if len(times) != 3 or not all(math.isfinite(t) and t > 0 for t in times):
            raise ValueError(f"{case} has invalid kernel times")
        medians.append(median(times))
    ratio = pair["vtc_over_ref"]
    if mamba:
        ratio = ratio[scope]
    if not math.isclose(medians[1] / medians[0], ratio, rel_tol=1e-9):
        raise ValueError(f"{case} has an inconsistent kernel ratio")
    return medians


def read_run(report, scope=None):
    """Separate fixed workload metadata from the code allowed to change."""
    if report["check_only"]:
        raise ValueError("Need a timing report")
    mamba = "results" in report
    if mamba:
        if scope is not None and scope not in SCOPES:
            raise ValueError("Expected a named Triton kernel scope")
        if report["status"] != "complete" or report["failures"]:
            raise ValueError("Incomplete Mamba report")
        cases = report["results"]
    else:
        if scope is not None:
            raise ValueError("EquiTriton always uses the single backward kernel")
        if report["suite"] != "equitriton" or not report["passed"]:
            raise ValueError("Incomplete EquiTriton report")
        cases = report["cases"]
    trees = report["checkouts"]
    if any(tree["dirty"] for tree in trees.values()):
        raise ValueError("Uncommitted changes in an operator checkout")
    inputs = {}
    builds = set()
    data = {}
    for name, pair in cases.items():
        if mamba:
            flags = pair["ref"]["flags"]
            if flags != pair["vtc"]["flags"]:
                raise ValueError(f"{name} has mismatched workload flags")
            phase = flags["phase"]
            if flags["op"] in ("angle-dt", "siso") or phase not in (
                "backward",
                "training",
            ):
                raise ValueError(f"{name} is outside the pure Triton suite")
            if phase == "training" and scope is None:
                raise ValueError(
                    "Choose a kernel scope explicitly for training reports"
                )
            if phase == "backward" and scope not in (None, "backward_triton"):
                raise ValueError("Forward and training times require a training report")
            workload = flags
            fingerprint = "inputs"
        else:
            if pair["control"]:
                continue
            if (
                pair["scope"] != "single_triton_kernel"
                or pair["phase"] != "backward_only"
            ):
                raise ValueError(f"{name} is outside the single-kernel suite")
            workload = {
                k: report[k]
                for k in ("shape", "dtype", "seed", "schedule", "mode", "fast_math")
            }
            fingerprint = "inputs_sha256"
        ref, vtc = pair["ref"], pair["vtc"]
        if (
            ref[fingerprint] != vtc[fingerprint]
            or ref["environment"] != vtc["environment"]
        ):
            raise ValueError(f"{name} has mismatched inputs or environments")
        env = deepcopy(ref["environment"])
        versions = env if mamba else env["packages"]
        # Keep binary fingerprints fixed across repetitions of one build.
        # The compiler change under test must be free to change *only*
        # the VTC and Enzyme artifacts between the two sets.
        hashes = env.get("compiler", {}).get("sha256", {})
        builds.add(
            (
                versions.pop("vtc"),
                versions.pop("enzyme-ad"),
                hashes.pop("vtc", None),
                hashes.pop("enzyme", None),
            )
        )
        inputs[name] = workload, ref[fingerprint], env
        data[name] = checked_times(name, pair, mamba, scope or "backward_triton")
    if len(builds) != 1:
        raise ValueError(
            "Need a nonempty report with a single VTC and compiler version"
        )
    return (
        (trees["ref"]["commit"], inputs),
        (trees["vtc"]["commit"], builds.pop()),
        data,
    )


def collect(reports, scope=None):
    checked = [read_run(report, scope) for report in reports]
    if not checked:
        raise ValueError("Need at least one complete report per set")
    fixed, build, _ = checked[0]
    if any(work != fixed or version != build for work, version, _ in checked):
        raise ValueError("Different workloads, devices or builds among repetitions")
    return fixed, [run for _, _, run in checked]


def timing_ratio(elapsed, reference):
    """Ignore floating-point cancellation when subtracting CUDA timestamps."""
    # Durations are microseconds from nanosecond timestamps. The tolerance
    # is one millionth of a nanosecond, well below any measured difference.
    if math.isclose(elapsed, reference, rel_tol=0, abs_tol=1e-9):
        return 1.0
    return elapsed / reference


def compare(before, after, *, scope=None):
    first, baseline = collect(before, scope)
    last, candidate = collect(after, scope)
    if first != last:
        raise ValueError("Changed reference, inputs, tuning policy or environment")
    rows = []
    for name in first[1]:
        old_ref, old = (
            median(values)
            for values in zip(*(run[name] for run in baseline), strict=True)
        )
        ref, new = (
            median(values)
            for values in zip(*(run[name] for run in candidate), strict=True)
        )
        old_ratios = [timing_ratio(run[name][1], run[name][0]) for run in baseline]
        ratios = [timing_ratio(run[name][1], run[name][0]) for run in candidate]
        rows.append(
            {
                "case": name,
                "scope": scope
                or (
                    "backward_triton"
                    if "results" in before[0]
                    else "single_triton_kernel"
                ),
                "before_runs": len(baseline),
                "after_runs": len(candidate),
                "before_ref_us": old_ref,
                "before_vtc_us": old,
                "before_ratio": timing_ratio(old, old_ref),
                "after_ref_us": ref,
                "after_vtc_us": new,
                "after_ratio": timing_ratio(new, ref),
                "vtc_speedup": timing_ratio(old, new),
                "before_ratio_min": min(old_ratios),
                "before_ratio_max": max(old_ratios),
                "after_ratio_min": min(ratios),
                "after_ratio_max": max(ratios),
            }
        )
    return sorted(rows, key=lambda row: (-row["before_ratio"], row["case"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, nargs="+", required=True)
    parser.add_argument("--after", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--scope", choices=SCOPES, help="required for Mamba training reports"
    )
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()

    def load(files):
        if len({p.resolve() for p in files}) != len(files):
            parser.error("Repeated input file within one set")
        return [json.loads(p.read_text()) for p in files]

    rows = compare(load(args.before), load(args.after), scope=args.scope)
    if args.csv:
        with args.csv.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(rows[0]["scope"])
    print("Case                   Before / hand   After / hand   VTC speedup")
    for row in rows:
        print(
            f"{row['case']:22} {row['before_ratio']:13.3f} {row['after_ratio']:14.3f} {row['vtc_speedup']:13.3f}"
        )
    means = [
        geometric_mean(r[k] for r in rows)
        for k in ("before_ratio", "after_ratio", "vtc_speedup")
    ]
    print(f"Geometric mean         {means[0]:13.3f} {means[1]:14.3f} {means[2]:13.3f}")
    print(
        f"{sum(r['after_ratio'] < 1 for r in rows)} of {len(rows)} faster than handwritten after tuning"
    )


if __name__ == "__main__":
    main()
