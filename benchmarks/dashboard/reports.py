"""Normalize successful, freshly measured run-benchmark.py reports to paired µs."""

import csv
import hashlib
import json
import math
from statistics import median


def load(path):
    with path.open() as f:
        return json.load(f)


def checked(row):
    if (
        row.get("error")
        or row.get("validation_failures")
        or row.get("dirty")
        or row.get("reused")
        or row.get("passed") is False
        or not row.get("errors")
    ):
        raise ValueError("Expected fresh, validated timings from clean checkouts")
    return row


def match(a, b, *keys):
    for key in keys:
        if a[key] != b[key]:
            raise ValueError(f"Reference and VTC disagree on {key}")


def point(suite, op, config, scope, a, b, ratio, control):
    """Verify the native VTC/ref ratio. Derive speedups only from the raw times."""

    def timing(samples):
        if not samples or not all(x > 0 and math.isfinite(x) for x in samples):
            raise ValueError(f"Invalid timings for {suite}/{op}/{config}/{scope}")
        return median(samples)

    ref, vtc = timing(a), timing(b)
    if not math.isclose(vtc / ref, ratio):
        raise ValueError(f"Inconsistent timing ratio for {suite}/{op}/{config}/{scope}")
    # A new reference, input or measurement protocol must break a history line.
    key = hashlib.sha256(json.dumps(control, sort_keys=True).encode()).hexdigest()[:20]
    return {
        "suite": suite,
        "op": op,
        "config": config,
        "scope": scope,
        "ref_us": ref,
        "vtc_us": vtc,
        "control": key,
    }


def rows(suite, path):
    if suite == "fla":
        with path.open(newline="") as f:
            for r in csv.DictReader(f):
                # FLA reports forward + backward milliseconds and already uses ref / VTC.
                yield point(
                    suite,
                    r["op"],
                    r["shape"],
                    "training",
                    [1000 * float(r["ref_ms"])],
                    [1000 * float(r["vtc_ms"])],
                    1 / float(r["speedup"]),
                    r["shape"],
                )
        return

    if suite in ("jvp", "nemo"):
        for filename in sorted(path.glob("*.json")):
            r = load(filename)
            if suite == "jvp":
                a, b = map(checked, r["measurements"])  # always a new --output-dir
                sig = a["signature"]
                if (sig["arm"], b["signature"]["arm"]) != ("ref", "vtc"):
                    raise ValueError("Invalid JVP arms")
                match(sig, b["signature"], "op", "inputs", "seed", "device", "torch", "triton")
                yield point(
                    suite,
                    sig["op"],
                    "fixed",
                    "jvp",
                    a["runs_us"],
                    b["runs_us"],
                    r["vtc_over_ref"],
                    (a["commit"], sig["inputs"], sig["seed"]),
                )
            else:
                a, b = checked(r["ref"]), checked(r["vtc"])
                sig = a["signature"]
                if r["benchmark_dirty"] or r["diagnostic"] or sig != b["signature"]:
                    raise ValueError("Unmatched NeMo comparison")
                for phase, ratios in r["vtc_over_ref"].items():
                    for name, ratio in ratios.items():
                        scope = name if name == "kernel" else phase
                        yield point(
                            suite,
                            r["op"],
                            r["config"],
                            scope,
                            a["timings"][phase]["runs_us"][name],
                            b["timings"][phase]["runs_us"][name],
                            ratio,
                            (a["commit"], sig["inputs"], sig["protocol"], sig["autotune"]),
                        )
        return

    report = load(path)
    if report.get("passed") is False or report.get("skipped") or report.get("benchmark_dirty"):
        raise ValueError(f"Incomplete {suite} report")
    if suite in ("liger", "flaggems"):
        liger = suite == "liger"
        for op, r in (report if liger else report["results"]).items():
            a, b = checked(r["ref"]), checked(r["vtc"])
            sig = a["signature"] if liger else a
            match(sig, b["signature"] if liger else b, "inputs", "seed", "dtype", "phase")
            config = sig["dtype"] if liger else f"{sig['config']} · {sig['dtype']}"
            ratios = r["vtc_over_liger" if liger else "vtc_over_ref"]
            for name, ratio in ratios.items():
                scope = "joint" if name == "kernel" and sig["phase"] == "forward" else name
                if scope == "forward_backward":
                    scope = "forward-backward"  # Same graph boundary as NeMo.
                yield point(
                    suite,
                    op,
                    config,
                    scope,
                    a["runs_us"][name],
                    b["runs_us"][name],
                    ratio,
                    (
                        a["commit"],
                        sig["inputs"],
                        sig["seed"],
                        sig.get("protocol"),
                        sig.get("replay"),
                        sig.get("timing_mode"),
                    ),
                )
    elif suite == "mamba":
        if report["status"] != "complete" or report["check_only"] or report["failures"]:
            raise ValueError("Expected a complete Mamba timing report")
        if report["benchmark"]["dirty"] or any(t["dirty"] for t in report["checkouts"].values()):
            raise ValueError("Uncommitted Mamba changes")
        for key, r in report["results"].items():
            a, b = checked(r["ref"]), checked(r["vtc"])
            match(a, b, "inputs", "active_inputs", "shapes", "outputs", "flags", "environment")
            flags = a["flags"]
            op, config = key.split("/")
            if (op, config, "backward") != (flags["op"], flags["config"], flags["phase"]):
                raise ValueError("Unexpected Mamba operator, configuration or phase")
            if set(r["vtc_over_ref"]) != {"backward_triton", "gpu_step"}:
                raise ValueError("Missing Mamba timing scope")
            for arm, data in (("ref", a), ("vtc", b)):
                if data["commit"] != report["checkouts"][arm]["commit"]:
                    raise ValueError("Inconsistent Mamba checkout")
            for name, ratio in r["vtc_over_ref"].items():
                # Multiple manual launches can implement a single pullback.
                yield point(
                    suite,
                    op,
                    f"{config} · {flags['dtype']}",
                    name,
                    a["runs_us"][name],
                    b["runs_us"][name],
                    ratio,
                    (a["commit"], a["inputs"], flags, report["protocol"]),
                )
    elif suite == "equitriton":
        if report["runner_dirty"] or any(t["dirty"] for t in report["checkouts"].values()):
            raise ValueError("Uncommitted EquiTriton changes")
        for op, r in report["cases"].items():
            a, b = checked(r["ref"]), checked(r["vtc"])
            match(a, b, "inputs_sha256")
            scope = "control" if r["control"] else "kernel"
            config = f"{report['shape'][0]} · {report['dtype']}"
            yield point(
                suite,
                op,
                config,
                scope,
                a["runs_us"],
                b["runs_us"],
                r["vtc_over_ref"],
                (report["checkouts"]["ref"]["commit"], a["inputs_sha256"], report["timing"]),
            )
    elif suite == "generative-recommenders":
        if any(report[t]["dirty"] for t in ("ref", "vtc")):
            raise ValueError("Uncommitted Recommenders changes")
        for r, a, b in zip(report["comparisons"], report["ref"]["rows"], report["vtc"]["rows"], strict=True):
            op, config = r["op"], r["config"]
            for arm in (checked(a), checked(b)):
                if (arm["op"], arm["config"]) != (op, config) or not r["passed"]:
                    raise ValueError("Unmatched Recommenders comparison")
            match(a, b, "inputs", "seeds", "timer")
            for name, ratio in r["vtc_over_handwritten"].items():
                scope = "kernel" if name == "kernel" else report["request"]["mode"]
                if a["timer"] == "eager-cuda-events":
                    scope = "eager step"
                if r["contract"] != "vjp":
                    scope = f"{r['contract']} {scope}"
                yield point(
                    suite,
                    op,
                    config,
                    scope,
                    a["runs_us"][name],
                    b["runs_us"][name],
                    ratio,
                    (report["ref"]["commit"], a["inputs"], a["seeds"], a["timer"]),
                )
    else:
        raise ValueError(f"Unknown comparison {suite}")
