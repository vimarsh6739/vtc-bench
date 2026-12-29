"""Run with Playwright and Chrome or Chromium. Uses only local test measurements."""

import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from build import build
from test_dashboard import record, run


class Browser(unittest.TestCase):
    def test_offline_chart_bookmarks_and_export(self):
        from playwright.sync_api import sync_playwright

        with TemporaryDirectory() as tmp, sync_playwright() as playwright:
            dest = Path(tmp)
            full = run(2, "full")
            full["rows"].append(dict(record(), scope="gpu_step", vtc_us=16))
            quick = run(3)
            old_gpu = dict(run(1), device="different")
            build(dest, [old_gpu, full, quick], False)
            chrome = shutil.which("google-chrome") or shutil.which("chromium")
            browser = playwright.chromium.launch(executable_path=chrome)
            page = browser.new_page(offline=True)
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto((dest / "index.html").as_uri())
            self.assertIn("Selected measurements", page.inner_text("#status"))
            self.assertIn("2.00×", page.inner_text("#values"))
            page.select_option("#scope", "gpu_step")
            self.assertIn("0.50×", page.inner_text("#values"))
            bookmark = page.url
            page.reload()
            self.assertEqual(page.input_value("#scope"), "gpu_step")
            page.select_option("#scope", "kernel")
            page.locator("#values .link").click()
            page.select_option("#metric", "speed")
            page.reload()
            self.assertEqual(page.input_value("#metric"), "speed")
            self.assertEqual(page.locator("#values tr").count(), 2)
            page.go_back()
            page.wait_for_function("document.querySelector('#metric').value === 'time'")
            page.set_viewport_size({"width": 360, "height": 750})
            self.assertTrue(page.evaluate("document.body.scrollWidth <= innerWidth"))
            with page.expect_download() as download:
                page.click("#download")
            self.assertEqual(download.value.path().read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
            # A link to an expired sweep must say so when a newer one replaces it.
            build(dest, [run(4, "full")], False)
            page.goto("about:blank")
            page.goto(bookmark)
            self.assertIn("no longer", page.inner_text("#status"))
            self.assertEqual(errors, [])
            browser.close()


if __name__ == "__main__":
    unittest.main()
