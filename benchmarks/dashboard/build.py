"""Build a portable, offline dashboard. Only rendering the default PNG needs Playwright."""

import argparse
import json
import math
import re
import shutil
import tempfile
from pathlib import Path

from reports import load


def validate(run):
    if run["profile"] not in ("quick", "full", "sample") or not run["rows"]:
        raise ValueError("Expected a completed timing run")
    if not re.fullmatch(r"[0-9a-f]{40}", run["commit"]):
        raise ValueError("Expected the full benchmark commit")
    if "vtc_commit" in run and not re.fullmatch(r"[0-9a-f]{40}", run["vtc_commit"]):
        raise ValueError("Expected the full compiler commit")
    if not all(run[k] for k in ("device", "gpu", "vtc", "enzyme", "triton", "torch", "pins")):
        raise ValueError("Missing build or device metadata")
    seen = set()
    coverage = {}
    for row in run["rows"]:
        key = tuple(row[k] for k in ("suite", "op", "config", "scope"))
        if key in seen or not row["control"]:
            raise ValueError(f"Duplicate or unidentified result {key}")
        seen.add(key)
        coverage.setdefault(row["suite"], set()).add((row["op"], row["config"]))
        for name in ("ref_us", "vtc_us"):
            if not math.isfinite(row[name]) or row[name] <= 0:
                raise ValueError(f"Invalid {name} for {key}")

    if run["profile"] != "sample" and run["coverage"] != {k: len(v) for k, v in coverage.items()}:
        raise ValueError("Timing coverage differs from the requested inventory")


def merge(runs):
    """Replace retries. A quick run never replaces the most recent full sweep."""
    by_build = {}
    for run in runs:
        validate(run)
        key = (
            run.get("vtc_commit"),
            run["profile"],
            run["commit"],
            run["vtc"],
            run["enzyme"],
            run.get("pool", run["device"]),
        )
        if run["profile"] == "sample":
            key += (tuple(sorted({r["suite"] for r in run["rows"]})),)
        by_build[key] = run
    ordered = sorted(by_build.values(), key=lambda r: r["order"])
    snapshots = [r for r in ordered if r["profile"] == "full"]
    history = [r for r in ordered if r["profile"] != "full"]
    return history[-50:] + snapshots[-1:]


def render_png(page_path):
    from playwright.sync_api import sync_playwright

    with sync_playwright() as playwright:
        chrome = shutil.which("google-chrome") or shutil.which("chromium")
        browser = playwright.chromium.launch(executable_path=chrome)
        page = browser.new_page(offline=True)
        page.goto(page_path.as_uri() + "#speedups")
        with page.expect_download(timeout=10000) as download:
            page.get_by_role("button", name="Download PNG").click()
        download.value.save_as(page_path.with_name("speedups.png"))
        browser.close()


def template():
    source = Path(__file__).with_name("dashboard.html").read_text()
    return source.replace("/*HISTORY*/", Path(__file__).with_name("history.js").read_text())


def build(dest, incoming, png):
    dest.mkdir(parents=True, exist_ok=True)
    state = dest / "state.json"
    runs = merge([*(load(state) if state.exists() else []), *incoming])
    if not runs:
        raise ValueError("Provide a measured run or an existing site with state.json")
    data = json.dumps(runs, allow_nan=False, separators=(",", ":"))
    html = template().replace("/*RUNS*/", data.replace("<", r"\u003c"))
    # Finish the browser export before touching a previous working dashboard.
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        out = Path(tmp).resolve()
        (out / "index.html").write_text(html)
        (out / "state.json").write_text(data + "\n")
        if png:
            render_png(out / "index.html")
        else:
            (dest / "speedups.png").unlink(missing_ok=True)
        for path in out.iterdir():
            path.replace(dest / path.name)
    print(f"Built {dest / 'index.html'} with {len(runs)} runs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "runs", nargs="*", type=Path, help="run.json files, or omit to rebuild stored results"
    )
    parser.add_argument("--site", type=Path, default=Path("results/site"))
    parser.add_argument("--png", action="store_true", help="also export the default chart in Chromium")
    args = parser.parse_args()
    build(args.site, [load(p) for p in args.runs], args.png)
