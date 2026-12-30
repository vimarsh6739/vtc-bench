"""Produce the compact validation table from a successful check-only JSON file."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

from benchmark import NAME, pair, select
from registry import OPS


def largest(rows, gradient):
    errors = [
        (error["l2"], row["config"], key)
        for row in rows
        for key, error in row["errors"].items()
        if key.startswith("d_") == gradient
    ]
    if not errors:
        return "—", "—"
    error, config, name = max(errors)
    if not error:
        return "0", "—"
    return f"{error:.3g}", f"`{config}/{name}`"


def scope(spec):
    if not spec.paired:
        return "Supplementary AD without a reference backward"
    if spec.contract == "full-precision-surrogate":
        return "Full-precision training surrogate"
    if spec.contract == "dormant-grid-vjp":
        return "Dormant persistent primal with the ordinary attention backward"
    if spec.single:
        return "One handwritten Triton backward launch"
    return "Multi-launch backward"


def revision(repo, sha):
    return f"[`{sha[:9]}`](https://github.com/{repo}/commit/{sha})"


def validate_outputs(row, request, requested):
    """Check that every requested output and gradient has passed its numeric limits."""
    gradients = {key for key in row["outputs"] if key.startswith("d_")}
    if "y0" not in row["outputs"] or gradients != {"d_" + name for name in requested}:
        raise ValueError(f"Missing primal or gradient in {row['op']}")
    if row["seed"] != request["seed"] or row["dtype"] != request["dtype"]:
        raise ValueError("Inconsistent seed or dtype")
    if not row["errors"] or row["errors"].keys() != row["outputs"].keys():
        raise ValueError("Missing output metrics")
    for key, error in row["errors"].items():
        for metric, limit in zip(("l2", "linf"), error["limits"], strict=True):
            if not (math.isfinite(error[metric]) and 0 <= error[metric] <= limit):
                raise ValueError(f"Failed {key} {metric} in {row['op']}")
        if error.get("code_mismatches"):
            raise ValueError("FP8 code mismatch")


def summarize(report, *, require_suite=False):
    request = report["request"]
    ref, vtc = report["ref"], report["vtc"]
    if report["schema"] != 1 or request["mode"] != "check":
        raise ValueError("Use a schema 1 check-only result")
    computed = pair(ref, vtc, request)
    if not report["passed"] or computed != report["comparisons"] or not all(r["passed"] for r in computed):
        raise ValueError("Report contains failed checks or inconsistent comparisons")
    builds = vtc["stack"].get("builds", {})
    dirty = (
        report["benchmark_dirty"]
        or ref["dirty"]
        or vtc["dirty"]
        or any(build.get("dirty") for build in builds.values())
    )
    if require_suite and report.get("submodule_pins") != {"ref": ref["commit"], "vtc": vtc["commit"]}:
        raise ValueError("Worker revisions differ from the benchmark gitlinks")
    if not computed:
        raise ValueError("Empty report")
    if require_suite and (dirty or list(map(tuple, request["pairs"])) != select(["all"], ["all"])):
        raise ValueError("Release summaries require clean checkouts and all configurations in list order")

    groups = defaultdict(lambda: defaultdict(list))
    for a, b in zip(ref["rows"], vtc["rows"], strict=True):
        spec = OPS[a["op"]]
        if a["config"] not in spec.configs or a["contract"] != spec.contract:
            raise ValueError("Report differs from this registry")
        for row in (a, b):
            requested = row["active"] if row is b or spec.paired else ()
            validate_outputs(row, request, requested)
        groups[scope(spec)][a["op"]].append((a, b))

    stack = vtc["stack"]
    packages = stack["packages"]
    definitions = sum(map(len, groups.values()))
    cases = "1 configuration" if len(computed) == 1 else f"All {len(computed)} configurations"
    kernels = "1 primal definition" if definitions == 1 else f"{definitions} primal definitions"
    lines = [
        "# Generative Recommenders validation",
        "",
        f"{cases} passed across {kernels} using `{request['dtype']}` and seed {request['seed']}. "
        f"The [runner guide](README.md) describes the FP64 checks and the [tracker](TRACKING.md) "
        "covers upstream discrepancies outside these configurations.",
        "",
        f"Run on {stack['gpu']} with driver {stack['driver']}, CUDA {stack['cuda']}, "
        f"Python {stack['python']}, PyTorch `{packages['torch']}`, Triton `{packages['triton']}`, "
        f"VTC `{packages['vtc']}` and Enzyme `{packages['enzyme-ad']}`.",
        "",
        f"Reference {revision('meta-recsys/' + NAME, ref['commit'])} · "
        f"Fork {revision('vimarsh6739/' + NAME, vtc['commit'])} · "
        f"Runner {revision('vimarsh6739/vtc-bench', report['benchmark_commit'])}",
        "",
        "Errors are the largest warmed relative L2 against FP64 across the listed cases for each definition. "
        "Y includes passive and replayed outputs. VJP includes all requested input gradients. "
        "The detail column identifies the largest VTC gradient error. A zero means exact agreement. "
        "Scratch is the largest generated reverse global scratch allocation in bytes per program. "
        "These checks include no timing.",
    ]
    paired = [row["op"] for row in computed if OPS[row["op"]].paired]
    if request.get("check_replays") and paired:
        eager = paired.count("helion-split")
        lines.extend(
            [
                "",
                "Both checkouts passed three backward and three full-step replays per paired case. "
                f"Each checkout tested {len(paired)} backward graphs, {len(paired) - eager} full-step "
                f"graphs and {eager} eager full steps.",
            ]
        )
    if dirty:
        lines.extend(["", "**This run included uncommitted changes.**"])
    for title, entries in groups.items():
        lines.extend(
            [
                "",
                f"## {title}",
                "",
                "| Operator | Cases | Ref Y | Ref VJP | VTC Y | VTC VJP | VTC case and gradient | Scratch |",
                "|---|---:|---:|---:|---:|---:|---|---:|",
            ]
        )
        for op, pairs in entries.items():
            handwritten, generated = zip(*pairs, strict=True)
            ref_y, _ = largest(handwritten, False)
            ref_grad, _ = largest(handwritten, True)
            vtc_y, _ = largest(generated, False)
            vtc_grad, detail = largest(generated, True)
            scratch = max(
                k["scratch_per_program"]
                for row in generated
                for k in row["launches"]
                if k["phase"] == "backward"
            )
            lines.append(
                f"| `{op}` | {len(pairs)} | {ref_y} | {ref_grad} | {vtc_y} | {vtc_grad} | {detail} | {scratch:,} |"
            )
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--require-suite", action="store_true", help="require a clean, complete suite")
    args = parser.parse_args()
    print(summarize(json.loads(args.report.read_text()), require_suite=args.require_suite))
