"""Optional CUDA managed-memory pool for correctness tests larger than device memory.

Use one process per test. Exclude this wrapper from all performance measurements.
"""

import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile

import torch

POOL_SOURCE = r"""
#include <cuda_runtime_api.h>
#include <stddef.h>
#include <stdio.h>

extern "C" void *managed_alloc(size_t n, int device, cudaStream_t stream) {
    void *p = nullptr;
    cudaError_t err = cudaMallocManaged(&p, n, cudaMemAttachGlobal);
    if (err != cudaSuccess) {
        fprintf(stderr, "cudaMallocManaged failed with %s\n", cudaGetErrorString(err));
        return nullptr;
    }
    return p;
}

extern "C" void managed_free(void *p, size_t n, int device, cudaStream_t stream) {
    cudaError_t err = cudaFree(p);
    if (err != cudaSuccess)
        fprintf(stderr, "cudaFree failed with %s\n", cudaGetErrorString(err));
}
"""


def run(args):
    if args[0] == "--pytest":
        sys.path.insert(0, os.getcwd())
        import fbgemm_gpu  # noqa: F401
        import pytest

        return pytest.main(args[1:])
    sys.path.insert(0, str(Path(args[0]).resolve().parent))
    sys.argv = args
    runpy.run_path(args[0], run_name="__main__")
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Usage: managed.py script.py [args] or managed.py --pytest [args]")
    cuda = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda"))
    with tempfile.TemporaryDirectory() as tmp:
        lib = str(Path(tmp) / "allocator.so")
        subprocess.run(
            [
                "c++",
                "-shared",
                "-fPIC",
                "-x",
                "c++",
                "-",
                "-o",
                lib,
                f"-I{cuda}/include",
                f"-L{cuda}/lib64",
                f"-Wl,-rpath,{cuda}/lib64",
                "-lcudart",
            ],
            input=POOL_SOURCE,
            text=True,
            check=True,
        )
        allocator = torch.cuda.memory.CUDAPluggableAllocator(lib, "managed_alloc", "managed_free")
        pool = torch.cuda.MemPool(allocator.allocator())
        # The pool only applies to the calling thread. Also run autograd
        # here so its allocations participate in the managed pool.
        with torch.cuda.use_mem_pool(pool), torch.autograd.set_multithreading_enabled(False):
            print("Using a CUDA managed-memory pool for validation", flush=True)
            result = run(sys.argv[1:])
            torch.cuda.synchronize()
            print("Peak allocated GiB", torch.cuda.max_memory_allocated() / 2**30, flush=True)
        raise SystemExit(result)
