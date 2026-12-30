"""Export only the public H100 dashboard to the Pages source directory."""

import argparse
import json
from pathlib import Path

from build import build, render_png

RUN_FIELDS = (
    "commit",
    "vtc_commit",
    "profile",
    "pool",
    "order",
    "measured",
    "date",
    "committed",
    "run_id",
    "vtc",
    "enzyme",
    "enzyme_jax",
    "enzyme_sha256",
    "torch",
    "triton",
    "cuda",
    "ptxas",
    "driver",
    "gpu",
    "pins",
    "coverage",
)
ROW_FIELDS = ("suite", "op", "config", "scope", "ref_us", "vtc_us", "control")
DOWNLOADS = """<div><b>Latest results:</b> <a href="speedups.png" download>Speedup figure (PNG)</a>
    · <a href="state.json" download>Measurements (JSON)</a></div>"""
REDIRECT = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>VTC benchmarks</title>
<meta http-equiv="refresh" content="0; url=benchmarks/"></head>
<body><a href="benchmarks/">VTC benchmarks</a></body></html>
"""


def public_run(run):
    """Allowlist report fields. Private notes, logs and machine IDs stay out of the export."""
    if (
        run.get("pool") != "H100"
        or "H100" not in run["gpu"]
        or run["profile"] != "quick"
        or not run.get("vtc_commit")
        or run.get("archived")
    ):
        raise ValueError("Only the quick H100 history can be published")
    result = {key: run[key] for key in RUN_FIELDS if key in run}
    result["rows"] = [{key: row[key] for key in ROW_FIELDS} for row in run["rows"]]
    result["device"] = "Modal " + result["gpu"]
    result["method"] = (
        "Paired median times after compilation and tuning. Each comparison checks its numerical results. "
        "Speedup is handwritten time divided by VTC time. Modal assigns an available H100 for each run."
    )
    if "fla" in run["coverage"]:
        result["method"] += (
            " Both FLA implementations are checked against FP64. Based includes the complete backward "
            "pass and gradient initialization. Cross-entropy and GRPO time only the named backward kernel."
        )
    if "run_id" not in run:
        result["note"] = "Initial Modal baseline"
    return result


def export(site, *, png=True):
    runs = json.loads((site / "state.json").read_text())
    docs = site / "docs"
    # Always regenerate from the validated history. Never carry arbitrary files
    # forward into a new public artifact.
    if docs.exists():
        raise FileExistsError(f"Use an empty Pages output directory: {docs}")
    dest = docs / "benchmarks"
    build(dest, [public_run(run) for run in runs], False)
    index = dest / "index.html"
    index.write_text(index.read_text().replace("<!--DOWNLOADS-->", DOWNLOADS if png else "", 1))
    if png:
        render_png(index.resolve())
    (docs / "index.html").write_text(REDIRECT)
    (docs / ".nojekyll").touch()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--site", type=Path, required=True, help="freshly built dashboard containing state.json"
    )
    export(parser.parse_args().site)
