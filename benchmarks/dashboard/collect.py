"""Run the existing comparison drivers sequentially on one dedicated CUDA device."""

import argparse
import hashlib
import json
import os
import runpy
import shlex
import subprocess
import sys
import tomllib
from datetime import UTC, datetime
from importlib.metadata import requires, version
from pathlib import Path

from build import validate
from reports import rows

ROOT = Path(__file__).resolve().parents[2]
RUNNER = [sys.executable, "run-benchmark.py"]
QUICK = {
    "liger": {op: {"kernel", "gpu_step"} for op in ("layer_norm", "rms_norm", "geglu", "softmax")},
    "jvp": {"qgdn-pre": {"jvp"}},
    "nemo": {"rnnt-kl": {"kernel", "backward", "forward-backward"}},
    "fla": {"based": {"backward"}, "ce": {"kernel"}, "grpo": {"kernel"}},
}
SUITES = runpy.run_path(str(ROOT / "run-benchmark.py"))["BENCHMARKS"]


def command(suite, quick, out):
    """Use the runners' native defaults for dtype, seeds, tuning and repetitions."""
    names = QUICK[suite] if quick else ["all"]
    args = [arg for name in names for arg in ("--op", name)]
    path = out / f"{suite}.json"
    if suite == "fla":
        if quick:
            return [sys.executable, "benchmarks/fla/quick.py", *args, "--output", str(path)], path
        path = path.with_suffix(".csv")
        args = ["--full", "--output", str(path)]
    elif suite == "liger":
        args += ["--retime", "--output-dir", str(out / "liger-cache"), "--report", str(path)]
    elif suite == "jvp":
        path = out / suite
        args += ["--retime", "--output-dir", str(path)]
    elif suite == "nemo":
        path = out / suite
        args += ["--config", "symmetric" if quick else "all", "--phase", "both", "--output-dir", str(path)]
    elif suite in ("equitriton", "mamba"):
        args += ["--report", str(path)]
    elif suite == "generative-recommenders":
        args += ["--config", "all", "--output", str(path)]
    elif suite == "flaggems":
        args += ["--kernel-only", "--output", str(path)]
    else:
        raise ValueError(f"Missing report adapter for {suite}")
    return [*RUNNER, suite, *args], path


def inventory(suite, quick):
    """Check completeness against the current registry, not a hard-coded total."""
    if quick:
        return set(QUICK[suite])
    if suite == "nemo":
        configs = runpy.run_path(str(ROOT / "benchmarks/nemo/cases.py"))["CONFIGS"]
        return {(name, config) for name, variants in configs.items() for config in variants}
    if suite == "generative-recommenders":
        ops = runpy.run_path(str(ROOT / "benchmarks/generative-recommenders/registry.py"))["OPS"]
        return {(name, config) for name, op in ops.items() if op.paired for config in op.configs}
    listing = subprocess.check_output([*RUNNER, suite, "--list"], cwd=ROOT, text=True)
    return {line.split()[0] for line in listing.splitlines() if line.strip()}


def check_coverage(suite, quick, measurements):
    detailed = not quick and suite in ("nemo", "generative-recommenders")
    expected = inventory(suite, quick)
    actual = {(r["op"], r["config"]) if detailed else r["op"] for r in measurements}
    if not expected or actual != expected:
        raise ValueError(
            f"Incomplete {suite} coverage. Missing {expected - actual}, unexpected {actual - expected}"
        )
    if quick:
        # Each figure uses one timing boundary per case. A whole step must
        # never silently replace a missing isolated kernel.
        for op in expected:
            case = [r for r in measurements if r["op"] == op]
            scopes = {r["scope"] for r in case}
            required = QUICK[suite][op]
            if scopes != required or len(case) != len(scopes) or len({r["config"] for r in case}) != 1:
                raise ValueError(f"Expected one configuration and scopes {sorted(required)} for {suite}/{op}")
    return len(expected)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def pins(suites, quick):
    modules = set(suites) - {"jvp"}
    if "jvp" in suites:
        cases = runpy.run_path(str(ROOT / "benchmarks/jvp/benchmark.py"))["OPS"]
        modules.update(cases[op] for op in (QUICK["jvp"] if quick else cases))
    links = {}
    for module in sorted(modules):
        for arm in ("ref", "vtc"):
            path = f"{module}-{arm}"
            pin = git("rev-parse", f"HEAD:{path}")
            if not (ROOT / path / ".git").exists() or git("-C", path, "rev-parse", "HEAD") != pin:
                raise ValueError(f"Initialize {path} at its pinned revision before timing")
            if git("-C", path, "status", "--porcelain"):
                raise ValueError(f"Uncommitted changes in {path}")
            links[path] = pin
    return links


def environment(compiler=None):
    import torch

    vtc, enzyme = version("vtc"), version("enzyme-ad")
    if compiler:
        from importlib.util import find_spec

        project = tomllib.loads((compiler / "pyproject.toml").read_text())["project"]
        if (
            vtc != project["version"]
            or Path(find_spec("vtc").origin).resolve() != compiler / "vtc/__init__.py"
        ):
            raise ValueError("Install the measured VTC checkout in editable mode")
    elif f"vtc=={vtc}" not in (ROOT / "requirements.txt").read_text().splitlines():
        raise ValueError("Install the VTC build pinned in requirements.txt")
    if not any(req.replace(" ", "") == f"enzyme-ad=={enzyme}" for req in requires("vtc")):
        raise ValueError("Install the exact enzyme-ad wheel required by VTC")
    if torch.cuda.device_count() != 1:
        raise ValueError("Select one dedicated GPU with CUDA_VISIBLE_DEVICES")
    device = torch.cuda.get_device_properties(0)
    uuid = str(device.uuid)
    driver = subprocess.check_output(
        ["nvidia-smi", f"--id=GPU-{uuid}", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
    ).strip()
    return {
        "gpu": device.name,
        "device": hashlib.sha256(uuid.encode()).hexdigest()[:12],
        "driver": driver,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "vtc": vtc,
        "enzyme": enzyme,
        "triton": version("triton"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=("quick", "full"))
    parser.add_argument(
        "--compiler", type=Path, help="use this clean, editable VTC checkout instead of requirements.txt"
    )
    parser.add_argument("--suite", choices=SUITES, help="test one suite without updating the full snapshot")
    parser.add_argument("--out", type=Path, default=Path("results/dashboard-run"), help="a fresh directory")
    parser.add_argument("--plan", action="store_true", help="print commands without importing CUDA")
    args = parser.parse_args()
    quick = args.profile == "quick"
    suites = list(QUICK) if quick else SUITES
    if args.suite:
        if args.suite not in suites:
            parser.error(f"Use full --suite {args.suite}")
        suites = [args.suite]
    out = args.out.resolve()
    if args.plan:
        for suite in suites:
            print(shlex.join(command(suite, quick, out)[0]))
        return
    if git("status", "--porcelain", "--ignore-submodules=all"):
        parser.error("Use a clean vtc-bench revision for published measurements")
    compiler = args.compiler.resolve() if args.compiler else None
    run = dict(
        profile="sample" if args.suite else args.profile,
        commit=git("rev-parse", "HEAD"),
        order=int(git("rev-list", "--first-parent", "--count", "HEAD")),
        date=datetime.now(UTC).date().isoformat(),
        measured=datetime.now(UTC).isoformat(timespec="seconds"),
        pins=pins(suites, quick),
        rows=[],
        coverage={},
        **environment(compiler),
    )
    if compiler:
        if git("-C", str(compiler), "status", "--porcelain"):
            raise ValueError("Use a clean VTC checkout")
        run["vtc_commit"] = git("-C", str(compiler), "rev-parse", "HEAD")
        run["order"] = int(git("-C", str(compiler), "rev-list", "--first-parent", "--count", "HEAD"))
    run["method"] = (
        "Paired medians in microseconds after compilation and tuning. Each runner uses its default "
        "inputs and checks. See the raw reports for trials."
    )
    if "fla" in suites:
        run["method"] += (
            " FLA checks both implementations against FP64 and times the full Based backward "
            "and isolated cross-entropy and GRPO backward kernels."
            if quick
            else " The full FLA sweep measures training calls and checks finiteness only."
        )
    if os.environ.get("GITHUB_RUN_ID"):
        run["run_id"] = os.environ["GITHUB_RUN_ID"]
    if args.suite:
        run["label"] = f"{args.suite} · {args.profile}"
        run["note"] = "Single-suite run"
    out.mkdir(parents=True, exist_ok=False)
    for suite in suites:
        cmd, path = command(suite, quick, out)
        print(shlex.join(cmd), flush=True)
        subprocess.run(cmd, cwd=ROOT, check=True)
        measurements = list(rows(suite, path))
        run["coverage"][suite] = check_coverage(suite, quick, measurements)
        run["rows"].extend(measurements)
    if (
        git("rev-parse", "HEAD") != run["commit"]
        or pins(suites, quick) != run["pins"]
        or git("status", "--porcelain", "--ignore-submodules=all", "--untracked-files=no")
    ):
        raise ValueError("Benchmark sources changed during measurement")
    if compiler and (
        git("-C", str(compiler), "rev-parse", "HEAD") != run["vtc_commit"]
        or git("-C", str(compiler), "status", "--porcelain")
    ):
        raise ValueError("VTC sources changed during measurement")
    validate(run)
    path = out / "run.json"
    path.with_suffix(".tmp").write_text(json.dumps(run, allow_nan=False, indent=2) + "\n")
    path.with_suffix(".tmp").replace(path)
    print(path)


if __name__ == "__main__":
    main()
