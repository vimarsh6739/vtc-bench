"""CPU checks for the protocol and the frozen inventory."""

import ast
import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmark import NAME, ROOT, git, package_build, pair, select
from registry import OPS
from compat import PORTS, ReferencePorts, prepare


class ProtocolTest(unittest.TestCase):
    def test_selection(self):
        self.assertEqual(select(["jagged-reverse"], []), [("jagged-reverse", "default")])
        self.assertEqual(len(select(["all"], [])), len(OPS))
        self.assertRaises(ValueError, select, ["jagged-reverse"], ["unknown"])

    def test_build_id(self):
        with patch("benchmark.distribution") as dist:
            direct = dist.return_value.read_text
            direct.return_value = None
            self.assertEqual(package_build("vtc"), {})
            direct.return_value = json.dumps(
                {
                    "url": "https://example.invalid/private.whl?token=hidden",
                    "archive_info": {"hashes": {"sha256": "digest"}},
                }
            )
            self.assertEqual(package_build("triton"), {"sha256": "digest"})
            direct.return_value = json.dumps(
                {"url": "file:///editable%20path", "dir_info": {"editable": True}}
            )
            with patch("benchmark.Path.exists", return_value=True), patch("benchmark.git") as repo:
                repo.side_effect = ["123abc", " M file"]
                self.assertEqual(package_build("vtc"), {"editable": True, "commit": "123abc", "dirty": True})
                self.assertEqual(repo.call_args.args[0], Path("/editable path"))

    def test_scope(self):
        for name, spec in OPS.items():
            with self.subTest(op=name):
                self.assertTrue(spec.configs)
                self.assertEqual(len(set(spec.configs)), len(spec.configs))
                self.assertEqual(spec.configs[0], "default")
                self.assertTrue(dict(spec.alternatives).keys() <= set(spec.configs))
                for config in spec.configs:
                    self.assertEqual(spec.single, len(spec.reference(config)) == 1)
                if not spec.paired:
                    self.assertIn(name, ("swiglu", "fp8-row-scale"))
                    self.assertEqual(spec.backward, ())
                elif name == "hstu-persistent":
                    self.assertTrue(spec.single)
                    self.assertEqual(spec.contract, "dormant-grid-vjp")
                elif spec.contract != "vjp":
                    self.assertEqual(name, "fp8-addmm-surrogate")
                    self.assertEqual(spec.contract, "full-precision-surrogate")

    def test_pairing(self):
        fields = dict(
            op="example",
            config="a",
            contract="vjp",
            single_backward=True,
            seed=42,
            dtype="float32",
            inputs="a",
            seeds="b",
            active=["x"],
            layout={},
            outputs={},
        )
        request = dict(pairs=[("example", "a")], mode="backward")
        ref = dict(stack={}, rows=[dict(**fields, median_us={"kernel": 2})])
        vtc = dict(stack={}, rows=[dict(**fields, median_us={"kernel": 3})])
        self.assertEqual(pair(ref, vtc, request)[0]["vtc_over_handwritten"]["kernel"], 1.5)
        bad = dict(ref, rows=[dict(ref["rows"][0], validation_failures=[{"output": "d_x"}])])
        self.assertRaises(ValueError, pair, bad, vtc, request)
        for a, b in ((bad, vtc), (ref, bad)):
            subset = pair(a, b, dict(request, mode="check"))
            self.assertFalse(subset[0]["passed"])
            self.assertEqual(subset[0]["vtc_over_handwritten"], {})
        self.assertTrue(pair(ref, vtc, dict(request, mode="check"))[0]["passed"])
        vtc["rows"][0]["contract"] = "full-precision-surrogate"
        self.assertRaises(ValueError, pair, ref, vtc, request)
        vtc["rows"][0]["contract"] = "vjp"
        for key in ("inputs", "seeds", "layout", "active", "single_backward", "dispatch", "timer"):
            with self.subTest(field=key):
                changed = dict(vtc, rows=[{**vtc["rows"][0], key: "different"}])
                self.assertRaises(ValueError, pair, ref, changed, request)
        self.assertRaises(ValueError, pair, ref, dict(vtc, stack={"gpu": "different"}), request)
        self.assertRaises(ValueError, pair, ref, dict(vtc, rows=[]), request)

    def test_unpaired_forward(self):
        x = dict(shape=[5, 3], dtype="torch.float32")
        y = dict(shape=[7, 5], dtype="torch.float32")
        row = dict(
            op="swiglu",
            config="gate-only",
            contract="forward-only-reference",
            single_backward=False,
            seed=42,
            dtype="float32",
            inputs="a",
            seeds="b",
            active=["gate"],
            layout={"gate": dict(**x, strides=[3, 1])},
            outputs={"y0": y},
        )
        request = dict(pairs=[("swiglu", "gate-only")], mode="check")
        ref = dict(stack={}, rows=[row])
        vtc = dict(stack={}, rows=[dict(row, outputs={"y0": y, "d_gate": x})])
        self.assertEqual(pair(ref, vtc, request)[0]["vtc_over_handwritten"], {})
        self.assertRaises(ValueError, pair, ref, ref, request)
        self.assertRaises(ValueError, pair, ref, vtc, dict(request, mode="backward"))

    def test_summary(self):
        from summarize import summarize

        error = dict(l2=0, linf=0, limits=[0, 0])
        shape = dict(shape=[1, 4], dtype="torch.float32")
        op = "jagged-reverse"
        row = dict(
            op=op,
            config="default",
            contract="vjp",
            single_backward=True,
            seed=42,
            dtype="float32",
            inputs="input",
            seeds="seed",
            active=["values"],
            layout={"values": shape},
            outputs=dict(y0=shape, d_values=shape),
            errors=dict(y0=error, d_values=error),
            launches=[dict(phase="backward", scratch_per_program=0)],
        )
        stack = dict(
            gpu="GPU",
            cuda="12.9",
            python="3",
            driver="575",
            packages=dict.fromkeys(("torch", "triton", "vtc", "enzyme-ad"), "build"),
        )
        arm = dict(stack=stack, commit="abcdef", dirty=False, rows=[row])
        request = dict(pairs=[(op, "default")], mode="check", seed=42, dtype="float32")
        report = dict(
            schema=1,
            benchmark_dirty=False,
            benchmark_commit="abcdef",
            passed=True,
            request=request,
            ref=arm,
            vtc=arm,
            comparisons=pair(arm, arm, request),
        )
        replay = dict(request, check_replays=True)
        self.assertRaisesRegex(ValueError, "incomplete", pair, arm, arm, replay)
        checked = dict(
            arm,
            rows=[
                dict(row, replays={k: {"backend": "cuda-graph", "count": 3} for k in ("backward", "step")})
            ],
        )
        self.assertRaisesRegex(ValueError, "incomplete", pair, arm, checked, replay)
        self.assertTrue(pair(checked, checked, replay)[0]["passed"])
        self.assertIn("`jagged-reverse` | 1 | 0 | 0 | 0 | 0", summarize(report))
        with self.assertRaisesRegex(ValueError, "gitlinks"):
            summarize(report, require_suite=True)
        report["submodule_pins"] = dict(ref="abcdef", vtc="abcdef")
        with self.assertRaisesRegex(ValueError, "all configurations"):
            summarize(report, require_suite=True)
        with patch("summarize.select", return_value=[(op, "default")]):
            self.assertIn("1 configuration passed", summarize(report, require_suite=True))
            stack["builds"] = {"vtc": {"editable": True, "dirty": True}}
            with self.assertRaisesRegex(ValueError, "clean"):
                summarize(report, require_suite=True)
            stack.pop("builds")
            replay_report = dict(
                report, ref=checked, vtc=checked, request=replay, comparisons=pair(checked, checked, replay)
            )
            self.assertIn("three backward", summarize(replay_report, require_suite=True))
        self.assertRaises(ValueError, summarize, dict(report, passed=False))
        error["linf"] = 0.1
        self.assertRaises(ValueError, summarize, report)

    def test_compatibility(self):
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp)
            records = prepare(ROOT / f"{NAME}-ref", dst, PORTS)
            self.assertEqual(len(records), len(PORTS))
            for record in records:
                text = (dst / "generative_recommenders/ops/triton" / record["file"]).read_text()
                port = ast.parse(text)
                self.assertNotIn("tl.make_block_ptr(", text)
                if record["file"] == "triton_addmm.py":
                    fork = ROOT / f"{NAME}-vtc" / "generative_recommenders/ops/triton/triton_addmm.py"

                    def tuner(tree):
                        kernel = next(
                            node
                            for node in tree.body
                            if isinstance(node, ast.FunctionDef) and node.name == "_addmm_fwd_tma_persistent"
                        )
                        return ast.unparse(kernel.decorator_list[0])

                    self.assertEqual(tuner(port), tuner(ast.parse(fork.read_text())))

    def test_port_paths(self):
        checkout = ROOT / f"{NAME}-ref"
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            one = ReferencePorts(checkout, cache, {"triton_layer_norm"})
            many = ReferencePorts(checkout, cache, PORTS)
            for finder in (one, many):
                self.assertIsNone(finder.find_spec("generative_recommenders.ops.triton.triton_jagged"))
            name = "generative_recommenders.ops.triton.triton_layer_norm"
            self.assertEqual(one.paths[name].parts[-2:], ("triton", "triton_layer_norm.py"))
            self.assertEqual(one.find_spec(name).origin, many.find_spec(name).origin)
            one.paths[name].write_text("invalid")
            with self.assertRaisesRegex(RuntimeError, "cached source"):
                ReferencePorts(checkout, cache, {"triton_layer_norm"})

    def test_fork_preserves_jit_and_tuning(self):
        def definitions(arm):
            root = ROOT / f"{NAME}-{arm}" / "generative_recommenders" / "ops"
            self.assertTrue(root.is_dir(), f"Initialize the {arm} submodule")
            result = {}
            for path in root.glob("triton*/*.py"):
                for node in ast.walk(ast.parse(path.read_text())):
                    if isinstance(node, ast.FunctionDef):
                        decorators = [ast.unparse(d) for d in node.decorator_list]
                        if any(d.partition("(")[0] == "triton.jit" for d in decorators):
                            result[path.relative_to(root), node.name] = decorators
                    if (
                        isinstance(node, ast.Call)
                        and isinstance(node.func, ast.Attribute)
                        and ast.unparse(node.func) == "vtc.autodiff"
                    ):
                        kwargs = {k.arg: ast.unparse(k.value) for k in node.keywords}
                        self.assertEqual(kwargs.get("fast_math"), "True", (path, node.lineno))
            return result

        reference, fork = definitions("ref"), definitions("vtc")
        self.assertEqual(len(reference), 89)
        for key, decorators in reference.items():
            with self.subTest(kernel=key):
                self.assertIn(key, fork)
                if key[1] == "_addmm_fwd_tma_persistent":
                    # The only key extension separates specializations with
                    # different TMA shared-memory requirements on both arms.
                    tuner = ast.parse(decorators[0], mode="eval").body
                    keys = next(kw.value for kw in tuner.keywords if kw.arg == "key")
                    self.assertEqual(ast.literal_eval(keys), ["M", "N", "K", "WARP_SPECIALIZE"])
                    keys.elts.extend([ast.Constant("BROADCAST_Y"), ast.Constant("DESCRIPTOR_DTYPES")])
                    decorators = [ast.unparse(tuner), *decorators[1:]]
                self.assertEqual(fork[key], decorators)

    def test_inventory(self):
        root = ROOT / f"{NAME}-ref" / "generative_recommenders"
        self.assertTrue(root.exists(), "Initialize the reference submodule")
        found = []
        bodies = {}
        # Search every tracked Python file, including tests and scripts.
        files = git(root.parent, "ls-files", "--", "*.py").splitlines()
        for rel in files:
            path = root.parent / rel
            source = path.read_text()
            if "triton.jit" in source:
                for node in ast.walk(ast.parse(source)):
                    if isinstance(node, ast.FunctionDef) and any(
                        ast.unparse(d).split("(")[0] == "triton.jit" for d in node.decorator_list
                    ):
                        found.append((node.name, f"{path.relative_to(root)}#L{node.lineno}"))
                        bodies[found[-1]] = node
        doc = Path(__file__).with_name("TRACKING.md").read_text()
        listed = re.findall(
            r"\[`(\w+)`\]\(https://github.com/[^)]+/generative_recommenders/(ops/[^)]+)\)", doc
        )
        self.assertCountEqual(listed, found)
        ids = {
            int(i): (name, source)
            for i, name, source in re.findall(
                r"^\| (\d+) \| \[`(\w+)`\]\(https://github.com/[^)]+/generative_recommenders/(ops/[^)]+)\)",
                doc,
                re.M,
            )
        }
        self.assertCountEqual(ids.values(), found)
        # Resolve duplicate JIT names locally before looking across modules.
        calls = {}
        for caller, (name, source) in ids.items():
            for call in ast.walk(bodies[name, source]):
                if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name):
                    continue
                candidates = [i for i, (callee, _) in ids.items() if callee == call.func.id]
                for i in candidates:
                    if len(candidates) == 1 or ids[i][1].split("#")[0] == source.split("#")[0]:
                        calls.setdefault(i, set()).add(caller)
        inline = doc.split("## Inline JIT helpers")[1].split("## ")[0]

        def statuses(section, count):
            rows = re.findall(r"^\| (\d+) \| [^|]+ \| ([^|]+) \| ([^|]+) \|$", section, re.M)
            self.assertEqual(len(rows), count)
            self.assertTrue(all(status.strip() for _, _, status in rows))
            return {int(i): callers for i, callers, _ in rows}

        backward = doc.split("## Backward-only kernels")[1].split("## ")[0]
        statuses(backward, 21)
        targets = {i: set(map(int, callers.split(", "))) for i, callers in statuses(inline, 28).items()}
        self.assertEqual(targets, calls)
        sources = {(n, url.split("#")[0]) for n, url in found}
        cases = {(s.primal, f"ops/{s.source}") for s in OPS.values()}
        self.assertEqual(len(cases), len(OPS))
        self.assertTrue(cases <= sources)
        for spec in OPS.values():
            for name in spec.setup:
                self.assertIn((name, f"ops/{spec.source}"), sources)
            for config in spec.configs:
                for name in spec.reference(config):
                    self.assertIn((name, f"ops/{spec.backward_source or spec.source}"), sources)
