"""Send only the tracked files at the requested Git tips to the offline GPU worker."""

import os
import subprocess
from pathlib import Path

MODULES = tuple(
    f"{project}-{arm}"
    for project in ("liger", "reward-hacking-propensity", "nemo", "fla")
    for arm in ("ref", "vtc")
)


def git(root, *args, **kwargs):
    return subprocess.check_output(["git", "--no-replace-objects", *args], cwd=root, **kwargs)


def rev(root, name="HEAD"):
    return git(root, "rev-parse", name).decode().strip()


def snapshot(bench, compiler):
    # A single pack deduplicates the many identical files between each pair.
    # No checkout credentials, untracked files or commit history are included.
    roots = [bench, compiler]
    for module in MODULES:
        checkout = bench / module
        if rev(checkout) != rev(bench, f"HEAD:{module}"):
            raise ValueError(f"Wrong commit in {module}")
        roots.append(checkout)
    objects = b"".join(git(root, "rev-list", "--objects", "--max-count=1", "HEAD") for root in roots)
    dbs = [
        git(root, "rev-parse", "--path-format=absolute", "--git-path", "objects").decode().strip()
        for root in roots[1:]
    ]
    return git(
        bench,
        "pack-objects",
        "--stdout",
        input=objects,
        env={**os.environ, "GIT_ALTERNATE_OBJECT_DIRECTORIES": os.pathsep.join(dbs)},
    )


def unpack(root, pack):
    root = Path(root).resolve()
    objects = root / "objects.git"
    git(root, "init", "-q", "--bare", str(objects))
    git(objects, "index-pack", "--stdin", input=pack)

    return objects


def restore(root, pack, bench_sha, compiler_sha):
    """Make shallow, independent checkouts sharing one read-only object database."""
    root = Path(root).resolve()
    objects = unpack(root, pack)

    def checkout(path, sha):
        git(root, "init", "-q", str(path))
        (path / ".git/objects/info/alternates").write_text(str(objects / "objects") + "\n")
        (path / ".git/shallow").write_text(sha + "\n")
        git(path, "checkout", "-q", "--detach", sha)
        if rev(path) != sha:
            raise ValueError(f"Wrong checkout at {path}")

    bench, compiler = root / "bench", root / "compiler"
    checkout(compiler, compiler_sha)
    checkout(bench, bench_sha)
    for module in MODULES:
        checkout(bench / module, rev(bench, f"HEAD:{module}"))
    return bench, compiler
