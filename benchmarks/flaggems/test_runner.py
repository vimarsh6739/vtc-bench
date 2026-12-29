"""CPU-only checks of the runner's failure paths and source provenance."""

import csv
from pathlib import Path
import re
import subprocess
import sys

import pytest

from .benchmark import compare
from .cases import OPS
from .dispatch import manifest, verify_dispatch
from .measurement import verify_launches

HERE = Path(__file__).resolve().parent


def test_list_without_site_packages():
    names = subprocess.check_output(
        [sys.executable, "-S", "run-benchmark.py", "flaggems", "--list"],
        cwd=HERE.parents[1],
        text=True,
    ).splitlines()
    assert names == list(OPS)
    assert len(names) == len(set(names))
    assert set(names) == set(manifest())


def test_entries_refer_to_frozen_sources():
    with (HERE / "sources.csv").open() as f:
        sources = {
            f"{r['path'].removeprefix('src/flag_gems/')}:{r['line']}:{r['name']}"
            for r in csv.DictReader(f)
        }
    owners = {}
    for entry in manifest().values():
        sha = entry["commit"]
        assert re.fullmatch("[0-9a-f]{40}", sha)
        assert set(entry["primal"].split("|")) <= sources
        assert set(entry["handwritten"].split("|")) <= sources
        # Activity variants can share one commit for their common primal.
        assert owners.setdefault(sha, entry["primal"]) == entry["primal"]


def launch(name):
    return {"kernel": name}


def test_dispatch_checks_both_arms_and_direction():
    glu = manifest()["glu"]
    row = dict(
        op="glu",
        arm="vtc",
        phase="backward",
        forward=[launch("glu_kernel_kernel_rank_2")],
        derivative=[launch("revdiffeglu_kernel_kernel_rank_1")],
    )
    verify_dispatch(glu, row)
    with pytest.raises(RuntimeError):
        verify_dispatch(glu, dict(row, arm="ref"))
    with pytest.raises(RuntimeError):
        verify_dispatch(glu, dict(row, derivative=[launch("revdiffeswiglu_kernel")]))
    with pytest.raises(RuntimeError):
        verify_dispatch(glu, dict(row, forward=[launch("swiglu_kernel")]))
    joint = dict(
        op="glu_jvp",
        arm="vtc",
        phase="forward_jvp",
        joint=[launch("fwddiffeglu_kernel_kernel_rank_2")],
    )
    verify_dispatch(manifest()["glu_jvp"], joint)
    with pytest.raises(RuntimeError):
        verify_dispatch(manifest()["glu_jvp"], dict(joint, joint=row["derivative"]))


def test_missing_or_extra_kernel_is_fatal():
    with pytest.raises(RuntimeError):
        verify_launches([], 1, True)
    with pytest.raises(RuntimeError):
        verify_launches([launch("revdiffex"), launch("handwritten")], 1, True)
    with pytest.raises(RuntimeError):
        verify_launches([launch("revdiffex")], 1, False)


def test_ratios_use_only_matching_scopes_and_inputs():
    keys = "op phase config dtype seed inputs shapes active types device software"
    base = dict.fromkeys(keys.split(), "same")
    reference = dict(base, runs_us={"backward": [1, 2, 4]})
    generated = dict(base, runs_us={"backward": [8, 4, 2], "kernel": [1]})
    assert compare(reference, generated) == {"backward": 2.0}
    for key in base:
        with pytest.raises(RuntimeError, match=key):
            compare(reference, dict(generated, **{key: "other"}))


def test_every_source_has_a_current_decision():
    from .coverage import join, read, render

    rows = list(join())
    assert len(rows) == len(read("sources.csv"))
    assert render(rows) == (HERE / "coverage.csv").read_text()
    actual = {r["definition"] for r in rows if r["status"] == "validated"}
    expected = {p for entry in manifest().values() for p in entry["primal"].split("|")}
    assert actual == expected
    reports = read("blockers.csv")
    assert all(all(r.values()) for r in reports)
    assert {r["definition"] for r in reports} == {
        r["definition"] for r in rows if r["status"] == "blocked"
    }
    for row in rows:
        if row["status"] in {"validated", "candidate", "blocked"}:
            assert row["counterparts"]
        if row["status"] in {"validated", "comparator"}:
            assert row["cases"]
        else:
            assert row["blocker"]


def test_precision_selection_respects_explicit_requests():
    from .benchmark import select_dtypes

    ops = ["log", "scaled_softmax"]
    assert select_dtypes(ops, None) == ({"log": "fp32", "scaled_softmax": "fp16"}, {})
    assert select_dtypes(ops, "bf16") == ({"log": "bf16", "scaled_softmax": "bf16"}, {})
    selected, skipped = select_dtypes(ops, "fp32")
    assert selected == {"log": "fp32"} and "scaled_softmax" in skipped
