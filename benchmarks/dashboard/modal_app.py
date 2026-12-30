"""Deploy from this directory with modal deploy --env vim-vtc-bench modal_app.py."""

import json
import os
import re
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

import modal
from ci import AUDIENCE, ISSUER, identity
from modal_image import benchmark_image
from source import restore

app = modal.App("vtc-bench")
modules = ("modal_image", "source", "ci")
worker = {
    "image": benchmark_image().add_local_python_source(*modules),
    "cpu": 4,
    "memory": 16384,
    "max_containers": 1,
    "timeout": 360,
    "retries": 0,
    "block_network": True,
    "restrict_modal_access": True,
    "single_use_containers": True,
}
gateway = (
    modal.Image.debian_slim(python_version="3.13")
    .pip_install("fastapi[standard]==0.170.4", "PyJWT[crypto]==2.15.1")
    .add_local_python_source(*modules)
)
calls = modal.Dict.from_name("vtc-bench-calls", create_if_missing=True)


@app.function(gpu="H100!", **worker)
def h100(pack, bench_sha, compiler_sha, run_id):
    """Run the quick suite in an offline container with no CI credentials."""
    started = time.monotonic()
    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / "benchmark.log"
        out = Path(tmp) / "bench/results/run"
        code = 1
        with log.open("w") as stream:
            try:
                bench, compiler = restore(tmp, pack, bench_sha, compiler_sha)
                # Offline resolution fails if the deployed Enzyme or Triton wheel
                # no longer satisfies the compiler's pyproject.toml.
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "pip",
                        "install",
                        "--no-index",
                        "--no-build-isolation",
                        "-e",
                        str(compiler),
                    ],
                    cwd=tmp,
                    check=True,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                )
                import torch
                from triton.backends.nvidia.compiler import get_ptxas

                assembler = get_ptxas(90)
                if (
                    os.getenv("TRITON_PTXAS_PATH")
                    or os.getenv("TRITON_PTXAS_BLACKWELL_PATH")
                    or min(int(v.split(".")[0]) for v in (torch.version.cuda, assembler.version)) < 13
                ):
                    raise ValueError("Expected CUDA 13+ with the default Triton assembler")
                print(torch.__version__, assembler, file=stream, flush=True)
                subprocess.run(
                    [
                        sys.executable,
                        "benchmarks/dashboard/collect.py",
                        "quick",
                        "--compiler",
                        str(compiler),
                        "--out",
                        str(out),
                    ],
                    cwd=bench,
                    env={**os.environ, "GITHUB_RUN_ID": run_id},
                    check=True,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                )
                path = out / "run.json"
                run = json.loads(path.read_text())
                if (
                    "H100" not in run["gpu"]
                    or run["vtc_commit"] != compiler_sha
                    or run["commit"] != bench_sha
                ):
                    raise ValueError("Wrong GPU or source revision")
                # Cloud instances rotate. Preserve the physical fingerprint but
                # group histories by exact GPU model and software environment.
                run.update(
                    pool="H100",
                    physical_device=run["device"],
                    device="Modal " + run["gpu"],
                    ptxas=assembler.version,
                )
                run["method"] += " Modal assigns an available GPU of this model for each run."
                path.write_text(json.dumps(run, allow_nan=False))
                code = 0
            except Exception:  # noqa: BLE001 - return diagnostics from the isolated worker
                traceback.print_exc(file=stream)
        reports = {
            str(p.relative_to(out)): p.read_text()
            for p in out.rglob("*.json")
            if p.is_file() and p.resolve().is_relative_to(out)
        }
        return {
            "code": code,
            "files": reports,
            "log": log.read_text(errors="replace")[-200000:],
            "seconds": round(time.monotonic() - started, 1),
        }


@app.function(image=gateway, max_containers=1, cpu=1, memory=1536, timeout=140, scaledown_window=30)
@modal.asgi_app(label="vtc-bench-ci", requires_proxy_auth=True)
def api():
    import jwt
    from fastapi import FastAPI, HTTPException, Request, Response

    web = FastAPI(openapi_url=None)
    keys = jwt.PyJWKClient(ISSUER + "/.well-known/jwks", timeout=10)

    def authorized(request):
        bearer = request.headers.get("X-GitHub-Identity", "")
        if not bearer.startswith("Bearer ") or len(bearer) > 16384:
            raise HTTPException(401)
        token = bearer.removeprefix("Bearer ")
        try:
            signing_key = keys.get_signing_key_from_jwt(token)
            claims = jwt.decode(
                token,
                signing_key.key,
                algorithms=["RS256"],
                audience=AUDIENCE,
                issuer=ISSUER,
                options={"require": ["exp", "iat", "nbf"]},
            )
            return identity(claims)
        except (jwt.PyJWTError, ValueError, TypeError):
            raise HTTPException(403) from None

    @web.post("/quick/{bench_sha}")
    async def start(bench_sha: str, request: Request):
        job = authorized(request)
        if not re.fullmatch("[0-9a-f]{40}", bench_sha):
            raise HTTPException(400)
        size = int(request.headers.get("Content-Length", "0"))
        if not 0 < size < 128 * 1024 * 1024:
            raise HTTPException(413)
        data = await request.body()
        if not data.startswith(b"PACK") or len(data) != size:
            raise HTTPException(400)
        # An Actions attempt can launch at most one measurement, even on a retried POST.
        if await calls.put.aio(job, "starting", skip_if_exists=True):
            compiler_sha, run_id, _ = job
            call = await h100.spawn.aio(data, bench_sha, compiler_sha, run_id)
            await calls.put.aio(job, call.object_id)
        return Response("{}", status_code=202, media_type="application/json")

    @web.get("/quick")
    async def poll(request: Request):
        handle = await calls.get.aio(authorized(request))
        if not handle or handle == "starting":
            raise HTTPException(404)
        try:
            return await modal.FunctionCall.from_id(handle).get.aio(timeout=15)
        except TimeoutError:
            return Response("{}", status_code=202, media_type="application/json")

    return web
