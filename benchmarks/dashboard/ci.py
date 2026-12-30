"""GitHub Actions client and validation for VTC's H100 quick suite."""

import http.client
import json
import os
import re
import time
import urllib.parse
from pathlib import Path

import enzyme_wheel as wheels
from source import MODULES, git, rev, snapshot

ISSUER = "https://token.actions.githubusercontent.com"
AUDIENCE = "https://modal.com/modal-labs/vim-vtc-bench/vtc-bench"
REPO = "EnzymeAD/vtc"
WORKFLOW = f"{REPO}/.github/workflows/benchmarks.yml@refs/heads/main"
HOST = "modal-labs-vim-vtc-bench--vtc-bench-ci.us-east.modal.run"


def identity(claims, *, registered=None):
    """Accept this main-branch workflow after verifying its OIDC signature."""
    expected = {
        "repository": REPO,
        "repository_id": "1491807832",
        "repository_owner_id": "91081904",
        "ref": "refs/heads/main",
        "workflow_ref": WORKFLOW,
        "environment": "benchmark-source",
    }
    if (
        any(claims.get(k) != v for k, v in expected.items())
        or claims.get("event_name") not in ("push", "workflow_dispatch")
        or not re.fullmatch("[a-f0-9]{40}", claims.get("sha", ""))
        or claims["sha"] != claims.get("workflow_sha")
        or not all(re.fullmatch("[0-9]+", claims.get(k, "")) for k in ("run_id", "run_attempt"))
    ):
        raise ValueError("Unexpected GitHub Actions identity")
    key = claims["sha"], claims["run_id"], claims["run_attempt"]
    if claims.get("runner_environment") == "github-hosted":
        return key
    if (
        claims.get("runner_environment") == "self-hosted"
        and claims.get("repository_visibility") == "private"
        and registered is not None
        and registered(key)
    ):
        return key
    raise ValueError("No matching GitHub job for this runner")


def exchange(host, method, path, token, data=None):
    headers = {"Authorization": "Bearer " + token}
    if host == HOST:
        headers = {
            "Authorization": "Bearer " + os.environ["VTC_MODAL_PROXY"],
            "X-GitHub-Identity": "Bearer " + token,
            "Content-Type": "application/octet-stream",
        }
    # Never forward a credential to a redirect target.
    conn = http.client.HTTPSConnection(host, timeout=145)
    try:
        conn.request(method, path, body=data, headers=headers)
        response = conn.getresponse()
        if response.status in (429, 502, 503, 504):
            raise ConnectionError(f"{host} returned HTTP {response.status} on {method}")
        if response.status not in (200, 202):
            raise RuntimeError(f"{host} returned HTTP {response.status} on {method}")
        return response.status, json.loads(response.read())
    finally:
        conn.close()


def authenticated_request(method, path, data=None):
    # Polling may span multiple token lifetimes. Ask Actions for a fresh ID each time.
    url = urllib.parse.urlsplit(os.environ["ACTIONS_ID_TOKEN_REQUEST_URL"])
    if url.scheme != "https" or not (url.hostname or "").endswith(".actions.githubusercontent.com"):
        raise ValueError("Unexpected GitHub identity service")
    query = url.query + "&" + urllib.parse.urlencode({"audience": AUDIENCE})
    _, token = exchange(
        url.hostname, "GET", url.path + "?" + query, os.environ["ACTIONS_ID_TOKEN_REQUEST_TOKEN"]
    )
    return exchange(HOST, method, path, token["value"], data)


def request(method, path, data=None):
    # Modal keys each POST by the signed run and attempt, so replay is safe
    # even if the response was lost after the worker was already started.
    for attempt in range(3):
        try:
            return authenticated_request(method, path, data)
        except (ConnectionError, TimeoutError, http.client.IncompleteRead):
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def authenticate():
    expected = {
        "sha": os.environ["GITHUB_SHA"],
        "run_id": os.environ["GITHUB_RUN_ID"],
        "attempt": os.environ["GITHUB_RUN_ATTEMPT"],
    }
    status, received = request("GET", "/identity")
    if status != 200 or received != expected:
        raise ValueError("Modal did not confirm this GitHub run and compiler revision")
    print(f"Modal verified {REPO} run {expected['run_id']} attempt {expected['attempt']}", flush=True)


def verify_reports(dest, run):
    """Recompute each reported timing from the native artifacts on the Actions runner."""
    from collect import QUICK, check_coverage, command
    from reports import rows

    if set(run["coverage"]) != set(QUICK):
        raise ValueError("Unexpected H100 suite selection")
    for suite in QUICK:
        expected = [r for r in run["rows"] if r["suite"] == suite]
        check_coverage(suite, True, expected)
        _, path = command(suite, True, dest)
        if list(rows(suite, path)) != expected:
            raise ValueError(f"Native {suite} timings disagree with run.json")


def save(dest, result, compiler, bench, run_id):
    from build import validate

    dest.mkdir(parents=True)
    (dest / "benchmark.log").write_text(result["log"])
    for name, contents in result["files"].items():
        if not re.fullmatch(r"[\w.-]+(?:/[\w.-]+)*\.json", name) or ".." in name.split("/"):
            raise ValueError("Unexpected report path")
        path = dest / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(contents)
    if result["code"] or not (dest / "run.json").exists():
        raise RuntimeError(
            "Benchmark preparation or measurement failed. See the raw artifact for diagnostics."
        )
    run = json.loads((dest / "run.json").read_text())
    validate(run)
    pin = wheels.resolve(compiler, rev(compiler))
    if (
        run["commit"] != rev(bench)
        or run["vtc_commit"] != rev(compiler)
        or run["run_id"] != run_id
        or run["profile"] != "quick"
        or run["enzyme"] != pin.version
        or run["enzyme_jax"] != pin.revision
        or not re.fullmatch("[a-f0-9]{64}", run["enzyme_sha256"])
        or run["pins"] != {name: rev(bench, f"HEAD:{name}") for name in MODULES}
        or run["pool"] != "H100"
        or "H100" not in run["gpu"]
        or min(int(run[k].split(".")[0]) for k in ("cuda", "ptxas")) < 13
    ):
        raise ValueError("Unexpected H100 report")
    verify_reports(dest, run)
    # Only the Actions checkout has the complete VTC commit graph.
    run["order"] = int(git(compiler, "rev-list", "--first-parent", "--count", "HEAD"))
    run["subject"] = git(compiler, "show", "-s", "--format=%s", "HEAD").decode().strip()[:240]
    run["committed"] = git(compiler, "show", "-s", "--format=%cI", "HEAD").decode().strip()
    (dest / "run.json").write_text(json.dumps(run, indent=2, allow_nan=False) + "\n")
    print(
        f"{run['gpu']} · CUDA {run['cuda']} · ptxas {run['ptxas']} · {len(run['rows'])} timings "
        f"in {result['seconds']} s",
        flush=True,
    )


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compiler", type=Path, required=True)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--out", type=Path)
    task.add_argument(
        "--auth-only", action="store_true", help="verify GitHub and Modal without submitting work"
    )
    args = parser.parse_args()
    bench = Path(__file__).resolve().parents[2]
    if rev(args.compiler) != os.environ["GITHUB_SHA"]:
        raise ValueError("Expected the triggering compiler revision")
    print(f"VTC {rev(args.compiler)} · vtc-bench {rev(bench)}", flush=True)
    authenticate()
    if args.auth_only:
        return
    pin = wheels.resolve(args.compiler, rev(args.compiler))
    print(f"Enzyme-JAX {pin.revision} · {pin.tag}", flush=True)
    data = snapshot(bench, args.compiler)
    print(f"Submitting one {len(data) / 1e6:.1f} MB checkout for H100", flush=True)
    request("POST", "/quick/" + rev(bench), data)
    deadline = time.monotonic() + 140 * 60
    while time.monotonic() < deadline:
        status, result = request("GET", "/quick")
        if status == 200:
            save(args.out, result, args.compiler, bench, os.environ["GITHUB_RUN_ID"])
            return
        print("Waiting for Enzyme wheel preparation and the H100 quick suite", flush=True)
        time.sleep(10)
    raise TimeoutError("Timed out waiting for Modal")


if __name__ == "__main__":
    main()
