"""Check positional and keyword compatibility of every public Triton module function."""

import ast
import unittest

from benchmark import NAME, ROOT


def signatures(path):
    return {
        f.name: f.args
        for f in ast.parse(path.read_text()).body
        if isinstance(f, ast.FunctionDef) and not f.name.startswith("_")
    }


def defaults(args):
    pos = [*args.posonlyargs, *args.args]
    return {
        param.arg: ast.unparse(value) if value is not None else None
        for param, value in zip(
            [*pos, *args.kwonlyargs],
            [*([None] * (len(pos) - len(args.defaults))), *args.defaults, *args.kw_defaults],
            strict=True,
        )
    }


class PublicAPI(unittest.TestCase):
    def test_upstream_calls_are_preserved(self):
        ref = ROOT / f"{NAME}-ref" / "generative_recommenders" / "ops"
        vtc = ROOT / f"{NAME}-vtc" / "generative_recommenders" / "ops"
        sources = sorted(ref.glob("triton*/*.py"))
        self.assertTrue(sources, "Initialize the reference submodule")
        for source in sources:
            path = source.relative_to(ref)
            fork = signatures(vtc / path)
            for name, original in signatures(source).items():
                with self.subTest(source=path, function=name):
                    self.assertIn(name, fork)
                    current = fork[name]
                    self.assertEqual(len(original.posonlyargs), len(current.posonlyargs))
                    self.assertEqual(
                        [arg.arg for arg in original.args],
                        [arg.arg for arg in current.args[: len(original.args)]],
                    )
                    for key in ("vararg", "kwarg"):
                        self.assertEqual(bool(getattr(original, key)), bool(getattr(current, key)))
                    # Extra optional parameters are allowed for callers
                    # that have retained the actual primal tensors.
                    expected, actual = defaults(original), defaults(current)
                    for arg, default in expected.items():
                        self.assertIn(arg, actual)
                        self.assertEqual(actual[arg], default, arg)
                    for extra in actual.keys() - expected.keys():
                        self.assertIsNotNone(actual[extra], extra)
