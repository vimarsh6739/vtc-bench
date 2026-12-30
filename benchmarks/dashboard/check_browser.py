"""Run with Playwright and Chrome or Chromium. Uses only local test measurements."""

import json
import shutil
import unittest
from contextlib import contextmanager
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread

from build import build
from pages import export
from test_dashboard import record, run


@contextmanager
def serve(docs):
    # Chromium treats separate file:// URLs as cross-origin. Exercise
    # same-origin downloads the way a reader visiting Pages would.
    handler = partial(SimpleHTTPRequestHandler, directory=str(docs))
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            thread.join()


class Browser(unittest.TestCase):
    def test_fla_group_starts_at_its_first_measurement(self):
        from playwright.sync_api import sync_playwright

        with TemporaryDirectory() as tmp, sync_playwright() as playwright:
            site = Path(tmp)
            old = dict(run(1), vtc_commit="a" * 40, pool="H100", ptxas="13.5", gpu="NVIDIA H100")
            first = dict(
                old,
                order=2,
                vtc_commit="b" * 40,
                commit="c" * 40,
                pins={**old["pins"], "fla-ref": "d" * 40, "fla-vtc": "e" * 40},
                coverage={"liger": 1, "fla": 3},
                rows=[
                    record(),
                    dict(record(), suite="fla", op="based", scope="backward"),
                    dict(record(), suite="fla", op="ce"),
                    dict(record(), suite="fla", op="grpo"),
                ],
            )
            build(site, [old, first], False)
            export(site, png=False)
            browser = playwright.chromium.launch(
                executable_path=shutil.which("google-chrome") or shutil.which("chromium")
            )
            page = browser.new_page(offline=True, viewport={"width": 375, "height": 760})
            page.goto((site / "docs/benchmarks/index.html").as_uri())
            page.click('a.toc-item[href="#benchmark-fla"]')
            page.wait_for_selector("#benchmark-fla svg a")
            self.assertEqual(page.locator("#benchmark-liger svg a").count(), 4)
            group = page.locator("#benchmark-fla")
            self.assertEqual(group.locator(".chartCard").count(), 3)
            self.assertEqual(group.locator("svg a").count(), 6)
            self.assertIn("BASED ATTENTION / FULL BACKWARD", group.inner_text().upper())
            repo = "https://github.com/vimarsh6739/flash-linear-attention"
            self.assertEqual(
                group.locator(".source-pair a").evaluate_all("links=>links.map(a=>a.href)"),
                [repo, repo + "/tree/" + "d" * 40, repo + "/tree/" + "e" * 40],
            )
            self.assertTrue(page.evaluate("document.body.scrollWidth <= innerWidth"))
            page.click('a.toc-item[href="#speedups"]')
            page.select_option("#suite", "fla")
            page.reload()
            self.assertEqual(page.locator("#values tr").count(), 3)
            page.click("details > summary")
            self.assertIn("FP64", page.inner_text("#method"))
            with page.expect_download() as download:
                page.click("#download")
            self.assertIn("fla-overview", download.value.suggested_filename)
            self.assertEqual(int.from_bytes(download.value.path().read_bytes()[16:20], "big"), 3480)
            page.select_option("#scope", "kernel")
            self.assertEqual(page.locator("#values tr").count(), 2)
            page.select_option("#scope", "backward")
            self.assertEqual(page.locator("#values tr").count(), 1)
            page.click("#values .link")
            self.assertEqual(page.inner_text("#values a"), "bbbbbbb")
            browser.close()

    def test_public_site_and_pinned_source_links(self):
        from playwright.sync_api import sync_playwright

        with TemporaryDirectory() as tmp:
            site = Path(tmp)
            sample = dict(
                run(1),
                vtc_commit="c" * 40,
                pool="H100",
                ptxas="13.5",
                gpu="NVIDIA H100",
                pins={"liger-ref": "a" * 40, "liger-vtc": "b" * 40},
                physical_device="private-instance",
                subject="private-subject",
            )
            build(site, [sample], False)
            export(site)
            public = site / "docs" / "benchmarks"
            with serve(site / "docs") as host, sync_playwright() as playwright:
                chrome = shutil.which("google-chrome") or shutil.which("chromium")
                browser = playwright.chromium.launch(executable_path=chrome)
                page = browser.new_page(viewport={"width": 360, "height": 760})
                page.goto(host + "/")
                page.wait_for_selector(".chartCard svg a")
                self.assertTrue(page.evaluate("document.body.scrollWidth <= innerWidth"))
                links = page.locator(".source-pair a").evaluate_all("links=>links.map(a=>a.href)")
                repo = "https://github.com/vimarsh6739/Liger-Kernel"
                self.assertEqual(links, [repo, repo + "/tree/" + "a" * 40, repo + "/tree/" + "b" * 40])
                for name in ("speedups.png", "state.json"):
                    with page.expect_download(timeout=5000) as download:
                        page.locator(f'.metadata a[href="{name}"]').click()
                    self.assertEqual(download.value.path().read_bytes(), (public / name).read_bytes())
                page.locator("#groups a").filter(has_text="Speedups").click()
                self.assertNotIn("undefined", page.text_content("#metadata"))
                browser.close()

    def test_compiler_history_grid(self):
        from playwright.sync_api import sync_playwright

        with TemporaryDirectory() as tmp, sync_playwright() as playwright:
            dest = Path(tmp)
            measurements = [
                dict(
                    run(1),
                    order=i,
                    vtc_commit=f"{i:040x}",
                    pool="H100",
                    ptxas="13.5",
                    gpu="NVIDIA H100",
                    physical_device=str(i),
                    subject="A change <b>in VTC</b>",
                )
                for i in range(1, 24)
            ]
            build(
                dest,
                [*measurements, dict(measurements[0], order=0, driver="another", vtc_commit="a" * 40)],
                False,
            )
            browser = playwright.chromium.launch(
                executable_path=shutil.which("google-chrome") or shutil.which("chromium")
            )
            page = browser.new_page(offline=True)
            errors = []
            page.on("pageerror", lambda err: errors.append(str(err)))
            page.goto((dest / "index.html").as_uri())
            page.wait_for_selector(".chartCard svg a")
            self.assertEqual(page.inner_text(".device-header"), "H100")
            self.assertEqual(page.locator(".chartCard svg a").count(), 40)
            point = page.locator(".chartCard svg a").last
            self.assertEqual(
                point.get_attribute("href"),
                "https://github.com/EnzymeAD/vtc/commit/" + measurements[-1]["vtc_commit"],
            )
            point.focus()
            self.assertIn("<b>in VTC</b>", page.inner_text("#chart-tip"))
            page.locator(".keys button").first.click()
            self.assertEqual(page.locator(".chartCard svg a").count(), 20)
            with page.expect_download() as download:
                page.click("#dl-button")
            self.assertEqual(len(json.loads(download.value.path().read_bytes())), 24)
            page.set_viewport_size({"width": 360, "height": 700})
            self.assertTrue(page.evaluate("document.body.scrollWidth <= innerWidth"))
            page.click('a.toc-item[href="#speedups"]')
            page.wait_for_selector("#chart")
            self.assertIn("VTC", page.inner_text("#byline"))
            page.click("#catalog-link")
            page.wait_for_selector(".chartCard")
            self.assertEqual(errors, [])
            browser.close()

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
