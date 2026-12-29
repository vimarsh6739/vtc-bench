"""Summarize paired NeMo timing runs. Use one --series per compiler and caller revision."""

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from statistics import geometric_mean, median


def read(directory):
    cases = {}
    for path in sorted(Path(directory).glob("*.json")):
        row = json.loads(path.read_text())
        ref, vtc = row["ref"], row["vtc"]
        key = row["op"], row["config"]
        if key in cases or row["diagnostic"] or not row.get("vtc_over_ref"):
            raise ValueError(f"{path} needs one successful timed comparison per case")
        if row["benchmark_dirty"] or ref["dirty"] or vtc["dirty"]:
            raise ValueError(f"Uncommitted changes in {path}")
        sig = ref["signature"]
        if sig != vtc["signature"] or not ref["errors"] or not vtc["errors"]:
            raise ValueError(f"Unverified comparison in {path}")
        if (sig["op"], sig["config"], sig["seed"]) != (*key, row["seed"]):
            raise ValueError(f"Input signature does not match {path}")
        if protocol(ref) != protocol(vtc):
            raise ValueError(f"Different measurement methods in {path}")
        cases[key] = row
    if not cases:
        raise ValueError(f"No timings in {directory}")
    return cases


def protocol(arm):
    return {
        phase: {k: v for k, v in measurement.items() if k not in ("events", "runs_us", "event_runs_us")}
        for phase, measurement in arm["timings"].items()
    }


def control(row):
    # Allow the compiler and VTC caller to change across series. Source
    # paths in CUBIN debug records also vary with the checkout directory.
    ref = row["ref"]
    sig = dict(ref["signature"])
    del sig["enzyme_ad"], sig["vtc"]
    build = dict(sig.pop("build"))
    hashes = dict(build.pop("sha256"))
    del hashes["enzyme"], hashes["vtc"]
    launches = {
        phase: [{k: v for k, v in launch.items() if k != "cubin_sha256"} for launch in values]
        for phase, values in ref["launches"].items()
    }
    scopes = {phase: sorted(values) for phase, values in row["vtc_over_ref"].items()}
    return ref["commit"], row["seed"], sig, build, hashes, launches, scopes, protocol(ref)


def identity(row):
    # A repeated trial must use the same binaries and launch parameters.
    return (
        row["benchmark_commit"],
        row["ref"]["signature"],
        [(arm["commit"], arm["launches"], arm["tuning"], protocol(arm)) for arm in (row["ref"], row["vtc"])],
    )


def timing(row, phase, scope):
    ref, vtc = (median(row[arm]["timings"][phase]["runs_us"][scope]) for arm in ("ref", "vtc"))
    ratio = row["vtc_over_ref"][phase][scope]
    if not (ref > 0 and vtc > 0 and math.isfinite(ref + vtc) and math.isclose(ratio, vtc / ref)):
        raise ValueError(f"Invalid timing for {row['op']}/{row['config']} {phase} {scope}")
    return ref, vtc, ratio


def event_rows(rows, phase):
    """Report individual event durations. The two arms can have different launch sequences."""
    for side in ("ref", "vtc"):
        traces = [row[side]["timings"][phase] for row in rows]
        pattern = traces[0].get("events")
        samples = []
        for trace in traces:
            groups = trace.get("event_runs_us")
            if not groups or not pattern:
                raise ValueError("Missing event durations. Rerun with the instrumented NeMo runner.")
            if trace["events"] != pattern:
                raise ValueError("CUDA event sequence changed across repeats")
            if len(groups) != trace["groups"] or any(len(g) != len(pattern) for g in groups):
                raise ValueError("Mismatched event counts")
            if any(not math.isfinite(t) or t < 0 for g in groups for t in g):
                raise ValueError("Invalid event duration")
            samples.append([median(d) for d in zip(*groups, strict=True)])
        launches = rows[0][side]["launches"]
        phases = ("backward",) if phase == "backward" else ("forward", "backward")
        names = [launch["name"] for step in phases for launch in launches[step]]
        if [e for e in pattern if e in names] != names:
            raise ValueError("CUDA events disagree with recorded Triton launches")
        for i, event in enumerate(pattern):
            if event in names:
                kind = "triton"
            elif event.startswith("Memcpy"):
                kind = "copy"
            elif event.startswith("Memset") or "FillFunctor" in event:
                kind = "fill"
            else:
                kind = "other"
            yield {
                "arm": side,
                "index": i,
                "kind": kind,
                "event_us": median(run[i] for run in samples),
                "event": event,
            }


def summarize(series, *, events=False):
    baseline = None
    for name, *directories in series:
        if not directories:
            raise ValueError(f"No directories for {name}")
        runs = [read(d) for d in directories]
        if baseline is None:
            baseline = runs[0]
        if any(run.keys() != baseline.keys() for run in runs):
            raise ValueError(f"Case sets differ for {name}")
        versions = {
            (
                r["benchmark_commit"],
                r["ref"]["commit"],
                r["vtc"]["commit"],
                r["ref"]["signature"]["device"],
                r["ref"]["signature"]["vtc"],
                r["ref"]["signature"]["enzyme_ad"],
            )
            for run in runs
            for r in run.values()
        }
        if len(versions) != 1:
            raise ValueError(f"Mixed revisions or devices within {name}")
        for key, original in baseline.items():
            rows = [run[key] for run in runs]
            first = rows[0]
            if control(first) != control(original):
                raise ValueError(f"Control differs across series for {name} {key}")
            if any(identity(row) != identity(first) for row in rows[1:]):
                raise ValueError(f"Build or launches differ across repeats for {name} {key}")
            for phase, scopes in first["vtc_over_ref"].items():
                for scope in scopes:
                    ref, vtc, ratios = zip(*(timing(row, phase, scope) for row in rows), strict=True)
                    if events:
                        continue
                    yield {
                        "series": name,
                        "op": key[0],
                        "config": key[1],
                        "phase": phase,
                        "scope": scope,
                        "repeats": len(runs),
                        "ref_us": median(ref),
                        "vtc_us": median(vtc),
                        "vtc_over_ref": median(ratios),
                        "min_ratio": min(ratios),
                        "max_ratio": max(ratios),
                        "vtc_version": first["vtc"]["signature"]["vtc"],
                        "caller": first["vtc"]["commit"],
                    }
                if events:
                    for event in event_rows(rows, phase):
                        yield {
                            "series": name,
                            "op": key[0],
                            "config": key[1],
                            "phase": phase,
                            "repeats": len(runs),
                            **event,
                            "vtc_version": first["vtc"]["signature"]["vtc"],
                            "caller": first["vtc"]["commit"],
                        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--series", nargs="+", action="append", required=True, metavar="NAME_OR_RUN")
    parser.add_argument("--events", action="store_true", help="Report individual CUDA events for each arm")
    args = parser.parse_args()
    labels = [s[0] for s in args.series]
    if len(labels) != len(set(labels)):
        parser.error("Each series needs a different name")
    rows = list(summarize(args.series, events=args.events))
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: f"{v:.6f}" if isinstance(v, float) else v for k, v in row.items()})
    if args.events:
        return
    for label in labels:
        for phase, scope in (("backward", "kernel"), ("backward", "phase"), ("forward-backward", "phase")):
            ratios = [r["vtc_over_ref"] for r in rows if (r["series"], r["phase"], r["scope"]) == (label, phase, scope)]
            if ratios:
                faster = sum(x < 1 for x in ratios)
                print(
                    f"{label} {phase} {scope}  {len(ratios)} cases  geometric mean {geometric_mean(ratios):.4f}x"
                    f"  {faster} below parity",
                    file=sys.stderr,
                )


if __name__ == "__main__":
    main()
