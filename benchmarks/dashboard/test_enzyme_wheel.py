"""Check compiler pins and the CPU build without any network or GPU access."""

import io
import time
import unittest
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import enzyme_wheel as wheels
from source import unpack
from test_ci import commit, git, project, rev

PIN = wheels.Pin("0.0.10+vtc.123456789.bbbbbbbbb", "a" * 40)
PROJECT = f'[project]\ndependencies=["triton>=3", "enzyme-ad=={PIN.version}"]'
INSTALLER = f"""
REPOSITORY = "{wheels.REPOSITORY}"
WHEEL_TAG = "{PIN.tag}"
REVISION = "{PIN.revision}"
raise RuntimeError("Do not execute the installer")
"""


def write_wheel(path, version=PIN.version):
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(f"enzyme_ad-{version}.dist-info/METADATA", f"Name: enzyme-ad\nVersion: {version}\n")
        archive.writestr("enzyme_ad/jax/enzyme_call.so", "stub")


class EnzymeBuild(unittest.TestCase):
    def test_pin_is_from_the_pushed_commit_even_if_the_checkout_has_changed(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = project(root, "compiler")
            (repo / "pyproject.toml").write_text(PROJECT)
            (repo / "scripts").mkdir()
            installer = repo / "scripts/install_enzyme.py"
            installer.write_text(INSTALLER)
            commit(repo, "publish wheel")
            first = rev(repo)
            installer.write_text(INSTALLER.replace(PIN.revision, "b" * 40))
            commit(repo, "change build revision")
            pack = git(repo, "pack-objects", "--stdout", input=git(repo, "rev-list", "--objects", "HEAD"))
            db = unpack(root, pack)
            self.assertEqual(wheels.resolve(db, first), PIN)
            self.assertEqual(wheels.resolve(db, rev(repo)).revision, "b" * 40)

    def test_reject_mismatched_tag_or_repository_before_building(self):
        for value in (wheels.REPOSITORY, PIN.tag, PIN.revision):
            with self.subTest(value=value), self.assertRaises(ValueError):
                wheels.read_pin(PROJECT, INSTALLER.replace(value, "other"))

    def test_cache_by_revision_and_version_and_check_digest_before_install(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = root / "volume"
            wheel = root / PIN.filename
            write_wheel(wheel, "1.0.0")
            with self.assertRaisesRegex(ValueError, "metadata"):
                wheels.cache(wheel, PIN, cache)
            write_wheel(wheel)
            self.assertIsNone(wheels.cached(PIN, cache))
            digest = wheels.cache(wheel, PIN, cache)
            self.assertEqual(wheels.cached(PIN, cache), digest)
            self.assertIsNone(wheels.cached(wheels.Pin(PIN.version, "b" * 40), cache))
            self.assertIsNone(wheels.cached(wheels.Pin(PIN.version + ".1", PIN.revision), cache))
            with patch("subprocess.run") as execute:
                wheels.install(root, PIN, digest, cache)
                self.assertIn("--no-index", execute.call_args.args[0])
                self.assertIn(str(cache / PIN.relative), execute.call_args.args[0])
                with (cache / PIN.relative).open("ab") as f:
                    f.write(b"changed")
                with self.assertRaisesRegex(ValueError, "Corrupt wheel"):
                    wheels.cached(PIN, cache)
                with self.assertRaisesRegex(ValueError, "changed"):
                    wheels.install(root, PIN, digest, cache)
                execute.assert_called_once()

    def test_build_requires_exact_git_revision_and_honors_original_deadline(self):
        with (
            TemporaryDirectory() as tmp,
            patch("subprocess.run") as execute,
            patch("enzyme_wheel.git") as git_cmd,
        ):
            src, log = Path(tmp), io.StringIO()
            with self.assertRaises(TimeoutError):
                wheels.build(PIN, src, log, deadline=time.time() - 1)
            execute.assert_not_called()
            git_cmd.return_value = b"b" * 40
            with self.assertRaisesRegex(ValueError, "does not point"):
                wheels.build(PIN, src, log, deadline=time.time() + 7200)
            execute.assert_called_once()
            self.assertIn(PIN.tag, execute.call_args.args[0])
            git_cmd.return_value = PIN.revision.encode()
            wheel = src / "bazel-bin" / PIN.filename
            write_wheel(wheel)
            self.assertEqual(wheels.build(PIN, src, log, deadline=time.time() + 200), wheel)
            self.assertLessEqual(execute.call_args.kwargs["timeout"], 170)
            command = execute.call_args.args[0]
            self.assertIn("--config=public_cache", command)
            self.assertIn("--jobs=16", command)
            self.assertEqual(command[-1], "//:wheel")
