"""CUDA image for the H100 quick suite and CPU-only Enzyme-JAX builder."""

import hashlib
import os
from pathlib import Path

import modal

WHEELS = {
    "triton-3.9.0+git5155a9a3-cp313-cp313-linux_x86_64.whl": "121268367ca5a95ecffeacf3f6d87efd4aa37bc57d0d9ec7bc05e7461bd37aef",
}
TORCH = (
    "https://download-r2.pytorch.org/whl/cu132/torch-2.12.1%2Bcu132-cp313-cp313-manylinux_2_28_x86_64.whl"
    "#sha256=934837287305234dc0e111ca004fbdd413da888af022cd21d76647e4fd28ed8e"
)


def benchmark_image():
    # The PyTorch wheel would pull in Triton 3.7. VTC requires 3.9, so use
    # PyTorch's remaining dependencies and the pinned Triton build below.
    base = (
        modal.Image.from_registry("python:3.13-slim-trixie")
        .apt_install("build-essential", "git", "ca-certificates")
        .uv_pip_install(
            "filelock",
            "typing-extensions>=4.10.0",
            "setuptools>=77,<82",
            "sympy>=1.13.3",
            "networkx>=2.5.1",
            "jinja2",
            "fsspec>=0.8.5",
            "cuda-toolkit[cublas,cudart,cufft,cufile,cupti,curand,cusolver,cusparse,nvjitlink,nvrtc,nvtx]==13.2.1",
            "cuda-bindings>=13.0.3,<14",
            "nvidia-cudnn-cu13==9.20.0.48",
            "nvidia-cusparselt-cu13==0.8.1",
            "nvidia-nccl-cu13==2.29.7",
            "nvidia-nvshmem-cu13==3.4.5",
        )
        .uv_pip_install(TORCH, extra_options="--no-deps")
        .uv_pip_install(
            "jax==0.11.0",
            "jaxlib==0.11.0",
            "absl-py>=2",
            "omegaconf==2.3.1",
            "einops==0.8.2",
            "numpy==2.4.6",
            "packaging==26.4",
            "psutil==7.2.2",
            "scipy==1.17.1",
            "transformers==5.24.1",
            "wheel",
            "pytest==9.0.3",
        )
    )
    root = Path(os.environ.get("VTC_WHEELS", "/wheels"))
    for name, expected in WHEELS.items():
        if modal.is_local():
            with (root / name).open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                    raise ValueError(f"Check release wheel {name}")
        base = base.add_local_file(root / name, "/wheels/" + name, copy=True)
    return base.run_commands(
        "python -m pip install --no-deps --no-index /wheels/*.whl",
        "python -c 'import torch, triton; from triton.backends.nvidia.compiler import get_ptxas_version; "
        "print(torch.__version__, triton.__version__, get_ptxas_version())'",
    ).env({"OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "PYTHONDONTWRITEBYTECODE": "1"})


def builder_image():
    # Use clang 18 like Enzyme-JAX CI. Bazelisk honors the source tag's .bazelversion.
    return (
        modal.Image.from_registry("ubuntu:24.04", add_python="3.13")
        .apt_install(
            "build-essential",
            "ca-certificates",
            "clang-18",
            "curl",
            "file",
            "git",
            "lld-18",
            "patch",
            "pkg-config",
            "unzip",
            "zip",
            "zstd",
        )
        .run_commands(
            "ln -s /usr/bin/ld.lld-18 /usr/local/bin/ld.lld",
            "echo 'int main() {}' | clang-18 -x c - -fuse-ld=lld -o /tmp/check-ld && /tmp/check-ld",
            "curl --fail --location --retry 3 --output /usr/local/bin/bazel "
            "https://github.com/bazelbuild/bazelisk/releases/download/v1.31.0/bazelisk-linux-amd64",
            "echo '37c6c243a5a0d2cb6a16a74012c108c47ae9eb5c0455251881e66e7f393a4ce1  /usr/local/bin/bazel' "
            "| sha256sum --check",
            "chmod +x /usr/local/bin/bazel",
        )
        .env({"CC": "/usr/bin/clang-18", "CXX": "/usr/bin/clang++-18"})
    )
