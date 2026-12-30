"""Check that Pages can only receive the public H100 measurement fields."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from pages import export, public_run
from test_dashboard import run


class Pages(unittest.TestCase):
    def test_publish_measurements_without_private_notes_or_machine_details(self):
        row = dict(run(1), vtc_commit="c" * 40, pool="H100", gpu="NVIDIA H100", ptxas="13.5")
        row.update(
            device="private-machine",
            physical_device="private-id",
            note="private-note",
            subject="private-commit-message",
            modal_app="private-app",
            method="private-description",
            diagnostics="private-logs",
        )
        row["rows"][0]["raw"] = "private-timings"
        with TemporaryDirectory() as tmp:
            site = Path(tmp)
            (site / "state.json").write_text(json.dumps([row]))
            (site / "raw.log").write_text("private-logs")
            export(site, png=False)
            docs = site / "docs"
            self.assertEqual({p.name for p in docs.iterdir()}, {"index.html", ".nojekyll", "benchmarks"})
            public = docs / "benchmarks"
            data = (public / "state.json").read_text()
            html = (public / "index.html").read_text()
            self.assertNotIn("private-", data + html)
            self.assertIn(data.strip(), html)
            self.assertIn(row["vtc_commit"], html)
            self.assertIn(row["commit"], html)
            self.assertIn("https://github.com/vimarsh6739/vtc-bench", html)
            self.assertIn("https://github.com/EnzymeAD/vtc", html)
            with self.assertRaises(FileExistsError):
                export(site, png=False)

    def test_reject_other_studies(self):
        sample = dict(run(1), vtc_commit="c" * 40, pool="H100", gpu="NVIDIA H100")
        for field in ({"archived": True}, {"profile": "full"}, {"pool": "A100"}, {"vtc_commit": None}):
            with self.subTest(field=field), self.assertRaises(ValueError):
                public_run({**sample, **field})
