"""GitHub job selection for VTC's private, on-demand CPU runner."""

import json
import re
import shlex
import subprocess

LABEL = "vtc-modal-private"
JOBS = "vtc-bench-runner-jobs"
REPO = "EnzymeAD/vtc"
WORKFLOW = ".github/workflows/benchmarks.yml"
PRIVATE_JOBS = ("measure", "publish", "check-publisher")


def github(path, method="GET", data=None):
    """Keep operator credentials local. Never log responses with runner credentials."""
    command = ["gh", "api", "-X", method, f"repos/{REPO}/" + path]
    if data is not None:
        command += ["--input", "-"]
    response = subprocess.run(
        command,
        input=json.dumps(data) if data is not None else None,
        capture_output=True,
        text=True,
        check=False,
    )
    if response.returncode:
        raise RuntimeError(f"GitHub {method} {path} failed. Check repository admin access.")
    return json.loads(response.stdout) if response.stdout else None


def identity(run):
    """Only issue private runner authorizations for this VTC workflow."""
    if (
        run["repository"]["id"] != 1491807832
        or run["repository"]["full_name"] != REPO
        or run["repository"]["private"] is not True
        or run["event"] not in ("push", "workflow_dispatch")
        or run["head_branch"] != "main"
        or run["path"] != WORKFLOW
        or run["name"] != "VTC benchmarks"
        or not re.fullmatch("[0-9a-f]{40}", run["head_sha"])
        or not all(re.fullmatch("[1-9][0-9]*", str(run[k])) for k in ("id", "run_attempt"))
    ):
        raise ValueError("Expected a private VTC benchmark run on main")
    return run["head_sha"], str(run["id"]), str(run["run_attempt"])


def queued_run():
    """Choose the oldest queued main run. Concurrency may hold newer pushes pending."""
    path = "actions/workflows/benchmarks.yml/runs?branch=main&status=queued&per_page=100"
    runs = github(path)["workflow_runs"]
    if runs:
        run = min(runs, key=lambda r: r["created_at"])
        identity(run)
        return run["id"]
    return None


def job_hook(key):
    """Fail before checkout if GitHub assigns the shared label to a different run."""
    sha, run_id, attempt = key
    expected = {
        "GITHUB_REPOSITORY": REPO,
        "GITHUB_WORKFLOW_REF": f"{REPO}/{WORKFLOW}@refs/heads/main",
        "GITHUB_REF": "refs/heads/main",
        "GITHUB_SHA": sha,
        "GITHUB_RUN_ID": run_id,
        "GITHUB_RUN_ATTEMPT": attempt,
    }
    script = ["#!/bin/sh", "set -eu"]
    for var, value in expected.items():
        script.append(f'test "${var}" = {shlex.quote(value)}')
    check = 'import json,sys; sys.exit(json.load(sys.stdin)["repository"]["private"] is not True)'
    script += [
        'case "$GITHUB_EVENT_NAME" in push|workflow_dispatch) ;; *) exit 1 ;; esac',
        f'case "$GITHUB_JOB" in {"|".join(PRIVATE_JOBS)}) ;; *) exit 1 ;; esac',
        f'python3 -I -c {shlex.quote(check)} < "$GITHUB_EVENT_PATH"',
    ]
    return "\n".join(script) + "\n"


def pending(run):
    path = f"actions/runs/{run['id']}/attempts/{run['run_attempt']}/jobs"
    jobs = github(path)["jobs"]
    queued = [j for j in jobs if j["status"] == "queued"]
    for job in queued:
        if (
            job["labels"] != [LABEL]
            or job["name"] not in PRIVATE_JOBS
            or job["head_sha"] != run["head_sha"]
            or job["run_id"] != run["id"]
        ):
            raise ValueError("Expected only the dedicated Modal CPU jobs")
    return queued
