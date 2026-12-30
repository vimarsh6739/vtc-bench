"""Process a private VTC workflow run with one isolated Modal CPU container per job."""

import os
import secrets
import signal
import subprocess
import time
from pathlib import Path
from threading import Timer

import modal
from runner_image import DIRECTORY, environment, image
from runner_jobs import JOBS, LABEL, github, identity, job_hook, pending, queued_run

app = modal.App("vtc-bench-actions")
registered = modal.Dict.from_name(JOBS, create_if_missing=True)


@app.function(
    image=image().add_local_python_source("runner_image", "runner_jobs"),
    cpu=(0.5, 2),
    memory=(1024, 4096),
    max_containers=1,
    timeout=9600,
    single_use_containers=True,
    retries=0,
    restrict_modal_access=True,
)
def listen(config, key):
    """Run just one GitHub job under an unprivileged account."""
    gate = Path("/opt/vtc-job.sh")
    gate.write_text(job_hook(key))
    gate.chmod(0o755)
    process = subprocess.Popen(
        ["./run.sh", "--jitconfig", config],
        cwd=DIRECTORY,
        env={**environment(), "ACTIONS_RUNNER_HOOK_JOB_STARTED": str(gate)},
        user="runner",
        group="runner",
        extra_groups=(),
        start_new_session=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    # Avoid waiting for a job canceled before pickup. The full job logs
    # stay on GitHub, where Actions masks secrets before displaying them.
    idle = Timer(240, os.killpg, args=(process.pid, signal.SIGTERM))
    idle.start()
    try:
        for line in process.stdout:
            if "Running job:" in line:
                idle.cancel()
                print("GitHub assigned a job", flush=True)
        if process.wait():
            raise RuntimeError(f"GitHub runner exited with {process.returncode}")
    finally:
        idle.cancel()


def execute(key):
    # Bootstrap a single-use identity. The operator's token never leaves gh.
    name = f"vtc-modal-{secrets.token_hex(8)}"
    spec = {"name": name, "runner_group_id": 1, "labels": [LABEL], "work_folder": "_work"}
    base = "actions/runners"
    data = github(base + "/generate-jitconfig", "POST", spec)
    runner_id = data["runner"]["id"]
    try:
        listen.remote(data["encoded_jit_config"], key)
    finally:
        # Successful JIT runners remove themselves. Clean up a registration
        # left behind if the container failed to start.
        for runner in github(base + "?per_page=100")["runners"]:
            if runner["id"] == runner_id and runner["name"] == name and not runner["busy"]:
                github(f"{base}/{runner_id}", "DELETE")


@app.local_entrypoint()
def main(run_id: int = 0):
    """Use GitHub's actual queued jobs, including the separate Pages publisher."""
    if not run_id:
        run_id = queued_run()
        if not run_id:
            print("No VTC benchmarks queued on main")
            return
    deadline = time.monotonic() + 3 * 3600
    while time.monotonic() < deadline:
        run = github(f"actions/runs/{run_id}")
        key = identity(run)
        if run["status"] == "completed":
            registered.pop(key, None)
            if run["conclusion"] != "success":
                raise RuntimeError(f"{run['html_url']} finished with {run['conclusion']}")
            print("Verified", run["html_url"])
            return
        jobs = pending(run)
        if not jobs:
            time.sleep(5)
            continue
        for job in jobs:
            if job["name"] == "measure":
                registered.put(key, job["id"])
        print(f"Starting one CPU job for {key[0]} in {run['html_url']}", flush=True)
        execute(key)
        time.sleep(4)
    raise TimeoutError("Timed out waiting for GitHub Actions")
