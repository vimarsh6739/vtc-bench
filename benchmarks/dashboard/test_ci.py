"""Exercise the CI boundary with temporary Git repositories and no external credentials."""

import json
import os
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import ci
import runner_jobs
from build import merge
from source import MODULES, git, restore, rev, snapshot
from test_dashboard import run


def commit(repo, subject):
    git(repo, "add", ".")
    git(repo, "-c", "user.name=CI", "-c", "user.email=test@example.com", "commit", "-qm", subject)


def project(root, name):
    repo = root / name
    git(root, "init", "-q", name)
    (repo / "file").write_text(name)
    commit(repo, name)
    return repo


class GitSource(unittest.TestCase):
    def test_checkout_is_clean_shallow_and_only_tracked(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            bench, compiler = project(root, "src"), project(root, "vtc")
            (compiler / "file").write_text("second")
            commit(compiler, "new release")
            repo = project(root, "upstream")
            for module in MODULES:
                git(bench, "-c", "protocol.file.allow=always", "submodule", "add", "-q", str(repo), module)
            commit(bench, "pin modules")
            (bench / "local").write_text("private")
            (compiler / "file").write_text("dirty")
            git(compiler, "config", "test.local", "not shared")
            pack = snapshot(bench, compiler)
            target = root / "worker"
            target.mkdir()
            b, c = restore(target, pack, rev(bench), rev(compiler))
            self.assertEqual(git(b, "status", "--porcelain"), b"")
            self.assertEqual((c / "file").read_text(), "second")
            self.assertFalse((b / "local").exists())
            self.assertNotIn("not shared", (c / ".git/config").read_text())
            self.assertEqual(git(c, "rev-list", "--count", "HEAD"), b"1\n")
            self.assertEqual([rev(b / n) for n in MODULES], [rev(repo)] * len(MODULES))
            (bench / MODULES[0] / "file").write_text("new pin")
            commit(bench / MODULES[0], "changed")
            with self.assertRaisesRegex(ValueError, "Wrong commit"):
                snapshot(bench, compiler)


class Trigger(unittest.TestCase):
    def test_runner_rejects_another_job_before_checkout(self):
        with TemporaryDirectory() as tmp:
            event = Path(tmp, "event.json")
            event.write_text(json.dumps({"repository": {"private": True}}))
            script = runner_jobs.job_hook(("d" * 40, "25", "2"))
            env = {
                "PATH": os.environ["PATH"],
                "GITHUB_REPOSITORY": ci.REPO,
                "GITHUB_WORKFLOW_REF": ci.WORKFLOW,
                "GITHUB_REF": "refs/heads/main",
                "GITHUB_SHA": "d" * 40,
                "GITHUB_RUN_ID": "25",
                "GITHUB_RUN_ATTEMPT": "2",
                "GITHUB_EVENT_NAME": "push",
                "GITHUB_JOB": "measure",
                "GITHUB_EVENT_PATH": str(event),
            }

            def allowed(**changes):
                assigned = subprocess.run(["sh", "-c", script], env={**env, **changes}, check=False)
                return assigned.returncode == 0

            self.assertTrue(allowed())
            self.assertTrue(allowed(GITHUB_EVENT_NAME="workflow_dispatch", GITHUB_JOB="check-publisher"))
            self.assertTrue(allowed(GITHUB_JOB="publish"))
            for var in set(env) - {"PATH", "GITHUB_EVENT_PATH"}:
                with self.subTest(var=var):
                    self.assertFalse(allowed(**{var: "other"}))
            event.write_text(json.dumps({"repository": {"private": False}}))
            self.assertFalse(allowed())

    def test_private_cpu_approval_must_match_main_and_run_attempt(self):
        run = {
            "repository": {"full_name": "EnzymeAD/vtc", "id": 1491807832, "private": True},
            "event": "workflow_dispatch",
            "id": 25,
            "run_attempt": 2,
            "head_sha": "d" * 40,
            "head_branch": "main",
            "path": ".github/workflows/benchmarks.yml",
            "name": "VTC benchmarks",
        }
        self.assertEqual(runner_jobs.identity(run), ("d" * 40, "25", "2"))
        with patch("runner_jobs.github") as github:
            github.return_value = {"workflow_runs": []}
            self.assertIsNone(runner_jobs.queued_run())
            github.return_value = {
                "workflow_runs": [
                    dict(run, id=30, created_at="2026-12-29"),
                    dict(run, created_at="2026-12-28"),
                ]
            }
            self.assertEqual(runner_jobs.queued_run(), 25)
        for changed in (
            {"repository": dict(run["repository"], private=False)},
            {"event": "pull_request"},
            {"head_branch": "scratch"},
            {"path": ".github/workflows/unrelated.yml"},
            {"run_attempt": "x"},
            {"id": 0},
        ):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                runner_jobs.identity({**run, **changed})
        job = {
            "name": "measure",
            "status": "queued",
            "run_id": 25,
            "head_sha": "d" * 40,
            "labels": ["vtc-modal-private"],
        }
        with patch("runner_jobs.github") as github:
            github.return_value = {"jobs": [job, dict(job, status="skipped")]}
            self.assertEqual(runner_jobs.pending(run), [job])
            github.assert_called_once_with("actions/runs/25/attempts/2/jobs")
            for changed in ({"labels": ["ubuntu-latest"]}, {"head_sha": "e" * 40}, {"name": "other"}):
                github.return_value = {"jobs": [{**job, **changed}]}
                with self.subTest(changed=changed), self.assertRaises(ValueError):
                    runner_jobs.pending(run)

    def test_auth_only_matches_issuer_response_without_submitting_a_job(self):
        env = {"GITHUB_SHA": "a" * 40, "GITHUB_RUN_ID": "24", "GITHUB_RUN_ATTEMPT": "1"}
        answer = {"sha": env["GITHUB_SHA"], "run_id": "24", "attempt": "1"}
        with (
            patch("builtins.print"),
            patch.dict(os.environ, env),
            patch("sys.argv", ["ci.py", "--compiler", "vtc", "--auth-only"]),
            patch("ci.rev", return_value=env["GITHUB_SHA"]),
            patch("ci.request", return_value=(200, answer)) as verify,
            patch("ci.snapshot") as pack,
        ):
            ci.main()
            verify.assert_called_once_with("GET", "/identity")
            pack.assert_not_called()
            for key in answer:
                verify.return_value = (200, dict(answer, **{key: "unexpected"}))
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, "did not confirm"):
                    ci.authenticate()

    def test_retries_transient_failure_but_never_replays_an_auth_rejection(self):
        with patch("ci.authenticated_request") as exchange, patch("ci.time.sleep"):
            exchange.side_effect = [TimeoutError, (202, {})]
            self.assertEqual(ci.request("POST", "/quick/sha", b"data"), (202, {}))
            self.assertEqual(exchange.call_count, 2)
            exchange.side_effect = RuntimeError("403")
            with self.assertRaisesRegex(RuntimeError, "403"):
                ci.request("GET", "/identity")
            self.assertEqual(exchange.call_count, 3)

    def test_only_vtc_main_can_trigger_a_run(self):
        claims = {
            "repository": "EnzymeAD/vtc",
            "repository_id": "1491807832",
            "repository_owner_id": "91081904",
            "workflow_ref": ci.WORKFLOW,
            "workflow_sha": "c" * 40,
            "sha": "c" * 40,
            "ref": "refs/heads/main",
            "event_name": "push",
            "run_id": "23",
            "run_attempt": "1",
            "runner_environment": "github-hosted",
            "environment": "benchmark-source",
        }
        self.assertEqual(ci.identity(claims), ("c" * 40, "23", "1"))
        self.assertEqual(ci.identity(dict(claims, event_name="workflow_dispatch")), ci.identity(claims))
        for key in claims:
            with self.subTest(key=key), self.assertRaises(ValueError):
                ci.identity({**claims, key: "invalid"})

        private = dict(claims, runner_environment="self-hosted", repository_visibility="private")
        registered = {ci.identity(claims): 12345}
        self.assertEqual(ci.identity(private, registered=registered.get), ci.identity(claims))
        with self.assertRaises(ValueError):
            ci.identity(private)
        for key, value in (
            ("repository_visibility", "public"),
            ("run_id", "24"),
            ("run_attempt", "2"),
            ("workflow_ref", ci.WORKFLOW.replace("main", "test")),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                ci.identity({**private, key: value}, registered=registered.get)

    def test_polls_use_a_fresh_identity_and_do_not_forward_credentials(self):
        env = {
            "ACTIONS_ID_TOKEN_REQUEST_URL": "https://host.actions.githubusercontent.com/oidc?api=1",
            "ACTIONS_ID_TOKEN_REQUEST_TOKEN": "actions",
            "VTC_MODAL_PROXY": "proxy",
        }
        with patch.dict(os.environ, env), patch("ci.http.client.HTTPSConnection") as connect:
            conn = connect.return_value
            conn.getresponse.return_value.status = 200
            conn.getresponse.return_value.read.side_effect = [
                b'{"value":"first"}',
                b"{}",
                b'{"value":"second"}',
                b"{}",
            ]
            ci.request("POST", "/quick/test", b"pack")
            ci.request("GET", "/quick")
            a, b, c, d = [call.kwargs["headers"] for call in conn.request.call_args_list]
            self.assertEqual(a, c)
            self.assertEqual(a, {"Authorization": "Bearer actions"})
            self.assertEqual(b["Authorization"], "Bearer proxy")
            self.assertEqual(b["X-GitHub-Identity"], "Bearer first")
            self.assertEqual(d["X-GitHub-Identity"], "Bearer second")
            conn.getresponse.return_value.status = 302
            with self.assertRaisesRegex(RuntimeError, "302"):
                ci.request("GET", "/quick")

    def test_receiving_invalid_files_and_partial_measurements(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = {"code": 1, "log": "trace", "files": {"../outside.json": "bad"}}
            with self.assertRaisesRegex(ValueError, "path"):
                ci.save(root / "one", result, root, root, "77")
            self.assertFalse((root / "outside.json").exists())
            result["files"] = {"liger-cache/softmax.json": json.dumps({"ok": True})}
            with self.assertRaisesRegex(RuntimeError, "failed"):
                ci.save(root / "two", result, root, root, "77")
            self.assertTrue((root / "two/liger-cache/softmax.json").exists())
            self.assertFalse((root / "two/run.json").exists())

    def test_actions_checks_medians_against_the_native_artifacts(self):
        import collect

        with (
            TemporaryDirectory() as tmp,
            patch.dict(collect.QUICK, {"jvp": collect.QUICK["jvp"]}, clear=True),
        ):
            from reports import rows

            root = Path(tmp)
            folder = root / "jvp"
            folder.mkdir()
            sig = {"op": "qgdn-pre", "seed": 42, "inputs": "x", "device": "d", "torch": "t", "triton": "tr"}
            arms = [
                {"errors": {"dy": 0}, "commit": "r", "runs_us": [t], "signature": dict(sig, arm=arm)}
                for arm, t in (("ref", 8), ("vtc", 4))
            ]
            raw = folder / "qgdn-pre.json"
            raw.write_text(json.dumps({"measurements": arms, "vtc_over_ref": 0.5}))
            run = {"rows": list(rows("jvp", folder)), "coverage": {"jvp": 1}}
            ci.verify_reports(root, run)
            run["rows"][0]["vtc_us"] = 2
            with self.assertRaisesRegex(ValueError, "Native jvp"):
                ci.verify_reports(root, run)
            raw.unlink()
            with self.assertRaisesRegex(ValueError, "Native jvp"):
                ci.verify_reports(root, run)

    def test_two_compiler_commits_with_same_version_remain_distinct(self):
        first = dict(run(1), vtc_commit="a" * 40, pool="H100", physical_device="first")
        second = dict(first, order=2, vtc_commit="b" * 40)
        retry = dict(second, physical_device="second")
        self.assertEqual(merge([second, first, retry]), [first, retry])
        with self.assertRaisesRegex(ValueError, "compiler commit"):
            merge([dict(first, vtc_commit="short")])
