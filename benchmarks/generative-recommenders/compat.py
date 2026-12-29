"""Prepare a temporary reference import tree for operators using unavailable Triton APIs."""

import argparse
import hashlib
from importlib.util import spec_from_file_location
from pathlib import Path
import shutil
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
PACKAGE = "generative_recommenders"
# Verify the source and the complete result. A revision change requires review.
PORTS = {
    "triton_hstu_attention": (
        "05070d908aba24b7f8189e367fdfffc5f3edf72b445c2fbc75062d2a614273d6",
        "abb65becabc6bc1f7ba68f98fdc556841239f1684b24f529d395260a1d87605f",
    ),
    "triton_addmm": (
        "b32ec27e224b8f5b7acbb5748789318516d360375f3956f30d082e9f5f340629",
        "fda45db32ee2f74e2b524ad7d4dd82e8a41c25f71c5094821d22c600b4b65693",
    ),
    "triton_layer_norm": (
        "2e8b4a97c3e577abd136019040e7f7d4929407eee0db7d763fc5798829c45322",
        "fed93f756ed0c1fe711a015f112a23e3112ac86a249673cd88ccdc2e12d7aba7",
    ),
    "triton_hstu_linear": (
        "371174e02a57c134515b1916a7babe6d7262a66c2b5493998fbe958e652e57ca",
        "73352e2fdf9cdd7ef06b1b878fed225041f8307ebba343a0fe64997297b7f197",
    ),
}
NEEDS = {
    "hstu-attention": "triton_hstu_attention",
    "hstu-persistent": "triton_hstu_attention",
    "addmm-tma": "triton_addmm",
    "layer-norm": "triton_layer_norm",
    "weighted-layer-norm": "triton_layer_norm",
    "rms-norm": "triton_layer_norm",
    "fp8-layer-norm": "triton_layer_norm",
    "ln-dropout-rng": "triton_hstu_linear",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(checkout, target, names):
    """Only write under the fresh target. Record every translated source file."""
    records = []
    shutil.copytree(checkout / PACKAGE, target / PACKAGE, ignore=shutil.ignore_patterns("__pycache__"))
    for name in sorted(names):
        src = target / PACKAGE / "ops" / "triton" / f"{name}.py"
        patch = HERE / "compat" / f"{name}.patch"
        before, after = PORTS[name]
        if digest(src) != before:
            raise RuntimeError(f"Unexpected reference source for {name}")
        subprocess.run(["git", "apply", "--unidiff-zero", str(patch)], check=True, cwd=target)
        if digest(src) != after:
            raise RuntimeError(f"Unexpected compatibility port for {name}")
        records.append(
            dict(file=src.name, original_sha256=before, port_sha256=after, patch_sha256=digest(patch))
        )
    return records


class ReferencePorts:
    """Resolve only the specified reference modules in the worker process.

    Triton 3.9 includes the absolute source filename in the tuning and JIT
    keys. Placing unchanged modules in a temporary tree forces even an
    unrelated 288-config BMM to tune again for each mixed suite.
    """

    def __init__(self, checkout, cache, names):
        self.paths = {}
        cache.mkdir(exist_ok=True, parents=True)
        with tempfile.TemporaryDirectory(dir=cache) as staging:
            temp = Path(staging)
            self.records = prepare(checkout, temp, names)
            for record in self.records:
                source = temp / PACKAGE / "ops" / "triton" / record["file"]
                target = cache / record["port_sha256"] / "triton" / record["file"]
                target.parent.mkdir(exist_ok=True, parents=True)
                if not target.exists():
                    source.replace(target)
                if digest(target) != record["port_sha256"]:
                    raise RuntimeError(f"Unexpected cached source for {source.name}")
                self.paths[f"{PACKAGE}.ops.triton.{source.stem}"] = target

    def find_spec(self, fullname, path=None, target=None):
        source = self.paths.get(fullname)
        if source is not None:
            return spec_from_file_location(fullname, source)
        return None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="fresh directory for upstream tests")
    args = parser.parse_args()
    print(prepare(HERE.parents[1] / "generative-recommenders-ref", args.directory, PORTS))
