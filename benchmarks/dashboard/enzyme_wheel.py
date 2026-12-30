"""Resolve the Enzyme build pinned by a specific VTC checkout without executing its installer."""

import ast
import hashlib
import re
import shutil
import time
import tomllib
import zipfile
from dataclasses import dataclass
from email.parser import BytesParser
from pathlib import Path

from source import git

REPOSITORY = "https://github.com/EnzymeAD/Enzyme-JAX.git"
CACHE = Path("/enzyme-wheels")


@dataclass(frozen=True)
class Pin:
    version: str
    revision: str

    @property
    def tag(self):
        return "vtc/wheel/" + self.version

    @property
    def filename(self):
        return f"enzyme_ad-{self.version}-py313-none-manylinux2014_x86_64.whl"

    @property
    def relative(self):
        return Path(self.revision) / self.filename


def read_pin(project, installer):
    dependencies = tomllib.loads(project)["project"]["dependencies"]
    (version,) = (d.removeprefix("enzyme-ad==") for d in dependencies if d.startswith("enzyme-ad=="))
    fields = {
        node.targets[0].id: node.value.value
        for node in ast.parse(installer).body
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and isinstance(node.value, ast.Constant)
    }
    pin = Pin(version, fields["REVISION"])
    if (
        not re.fullmatch(r"[0-9]+(?:\.[0-9]+)*\+vtc\.[a-z0-9]+(?:\.[a-z0-9]+)*", version)
        or not re.fullmatch("[a-f0-9]{40}", pin.revision)
        or fields["REPOSITORY"] != REPOSITORY
        or fields["WHEEL_TAG"] != pin.tag
    ):
        raise ValueError("The Enzyme version, wheel tag and installer must agree")
    return pin


def resolve(repo, sha):
    """Read from the exact Git commit rather than mutable files on disk."""
    return read_pin(
        git(repo, "show", f"{sha}:pyproject.toml").decode(),
        git(repo, "show", f"{sha}:scripts/install_enzyme.py").decode(),
    )


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check(path, pin):
    if path.name != pin.filename:
        raise ValueError(f"Expected {pin.filename}")
    with zipfile.ZipFile(path) as archive:
        (metadata,) = (name for name in archive.namelist() if name.endswith(".dist-info/METADATA"))
        fields = BytesParser().parsebytes(archive.read(metadata))
        if (
            fields["Name"].replace("_", "-") != "enzyme-ad"
            or fields["Version"] != pin.version
            or "enzyme_ad/jax/enzyme_call.so" not in archive.namelist()
        ):
            raise ValueError("Incorrect Enzyme wheel metadata or missing native library")
    return digest(path)


def cached(pin, root=CACHE):
    path = root / pin.relative
    manifest = path.with_suffix(".sha256")
    if not manifest.is_file():
        return None
    expected = manifest.read_text().strip()
    if not path.is_file() or check(path, pin) != expected:
        raise ValueError(f"Corrupt wheel for {pin.revision}")
    return expected


def cache(path, pin, root=CACHE):
    checksum = check(path, pin)
    dest = root / pin.relative
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, dest)
    # The sidecar is the completion marker. Ignore partial builds on a retry.
    dest.with_suffix(".sha256").write_text(checksum + "\n")
    return checksum


def install(compiler, pin, checksum, root=CACHE, **kwargs):
    """Resolve normal project dependencies offline, with only the exact wheel available."""
    import subprocess
    import sys

    path = root / pin.relative
    if check(path, pin) != checksum:
        raise ValueError("Enzyme wheel changed between resolution and installation")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-index",
            "--no-build-isolation",
            str(path),
            "-e",
            str(compiler),
        ],
        check=True,
        **kwargs,
    )


def build(pin, source, log, *, deadline, analysis_only=False):
    """Build the public wheel tag after confirming its immutable Git revision."""
    import subprocess

    def remaining(limit):
        seconds = min(limit, deadline - time.time() - 30)
        if seconds <= 0:
            raise TimeoutError("Enzyme build exceeded its two-hour window")
        return seconds

    subprocess.run(
        [
            "git",
            "clone",
            "--quiet",
            "--depth",
            "1",
            "--no-tags",
            "--branch",
            pin.tag,
            REPOSITORY,
            str(source),
        ],
        check=True,
        stdout=log,
        stderr=subprocess.STDOUT,
        timeout=remaining(180),
    )
    if git(source, "rev-parse", "HEAD").decode().strip() != pin.revision:
        raise ValueError(f"{pin.tag} does not point to {pin.revision}")
    # Mirror scripts/install_enzyme.py. The build container is uncredentialed
    # and has no write access to either the compiler checkout or the wheel cache.
    subprocess.run(
        [
            "bazel",
            "--batch",
            "--host_jvm_args=-Xmx6g",
            "build",
            "--config=public_cache",
            "--repo_env=HERMETIC_PYTHON_VERSION=3.13",
            "--repo_env=CC=/usr/bin/clang-18",
            "--jobs=16",
            "--color=no",
            "--curses=no",
            "--show_progress_rate_limit=30",
            "--linkopt=-fuse-ld=lld",
            *(["--nobuild"] if analysis_only else []),
            "//:wheel",
        ],
        cwd=source,
        check=True,
        stdout=log,
        stderr=subprocess.STDOUT,
        timeout=remaining(6900),
    )
    if not analysis_only:
        path = source / "bazel-bin" / pin.filename
        check(path, pin)
        return path
