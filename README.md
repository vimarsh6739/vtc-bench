# vtc-bench

Benchmarks for [VTC](https://github.com/EnzymeAD/vtc), which differentiates Triton programs.

[Workloads](benchmarks/README.md#workloads) · [Ablations](benchmarks/README.md#ablations) · [Compiler and regression checks](benchmarks/README.md#compiler-and-regression-checks) · [Reverse-mode tape requirements](benchmarks/README.md#reverse-mode-tape-requirements)

## Artifact evaluation

Use a CUDA PyTorch environment with Triton 3.9. The [benchmark requirement](requirements.txt) selects VTC's `staging` extra, which pins the Triton-enabled `enzyme_ad` wheel. With both wheels in one directory, run `python -m pip install --find-links /path/to/wheels -r requirements.txt`.

For an editable install, use the sibling VTC checkout at `0.1.0.dev1` and [Enzyme-JAX staging at `c8a41701c`](https://github.com/EnzymeAD/Enzyme-JAX/commit/c8a41701ce2fc172d83c8363538f56a6fe2812f4). That build pins [Enzyme staging at `33b9b8214`](https://github.com/EnzymeAD/Enzyme/commit/33b9b821473a7dfc44d51552a91063f24c1ded8d). Start in this repository's root. The wheel must match the Python version of the active environment.

```sh
mamba activate triton-dev
(cd ../Enzyme-JAX-triton-ad && bazel build --repo_env=HERMETIC_PYTHON_VERSION=3.13 //:wheel)
python -m pip install -r requirements.txt -e ../vtc --find-links ../Enzyme-JAX-triton-ad/bazel-bin
cd benchmarks
python saxpy/saxpy.py
python saxpy/saxpy.py --steps 3
python dflash_replay/dflash_replay.py
```

The [artifact guide](benchmarks/README.md) lists the workloads, dataset and model requirements, validation criteria, and commands for recording the evaluation environment. The suite was migrated from the [Triton AD benchmark tree at ba9d55b](https://github.com/vimarsh6739/triton/tree/ba9d55b13798ed69b9e305a2dcfa85942f8c012a/benchmarks).
