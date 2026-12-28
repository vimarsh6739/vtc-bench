# vtc-bench

Benchmarks for [VTC](https://github.com/EnzymeAD/vtc), which differentiates Triton programs.

[Workloads](benchmarks/README.md#workloads) · [Ablations](benchmarks/README.md#ablations) · [Compiler and regression checks](benchmarks/README.md#compiler-and-regression-checks) · [Reverse-mode tape requirements](benchmarks/README.md#reverse-mode-tape-requirements)

## Flash Linear Attention

Clone with `git clone --recurse-submodules git@github.com:vimarsh6739/vtc-bench.git`
to get both [FLA implementations](benchmarks/fla/).
For an existing checkout, run `git submodule update --init --recursive`.

After [setting up FLA](benchmarks/fla/#setup), run from the repository root.

```sh
python run-benchmark.py --list
python run-benchmark.py fla --op l2norm
```

## Artifact evaluation

Use a CUDA PyTorch environment with Triton 3.9. The [benchmark requirement](requirements.txt) pins [VTC `0.1.0.dev25`](https://github.com/EnzymeAD/vtc/commit/f4ba24c9beb72dcdff595b97620db2774b708149), which requires the exact Triton-enabled `enzyme-ad` wheel. With both wheels in one directory, run `python -m pip install --find-links /path/to/wheels -r requirements.txt`.

For an editable install with a sibling VTC checkout, install the [build prerequisites](https://github.com/EnzymeAD/vtc#install) and run from this repository's root.

```sh
mamba activate triton-dev
python ../vtc/scripts/install_enzyme.py
python -m pip install -r requirements.txt -e ../vtc
cd benchmarks
python saxpy/saxpy.py
python saxpy/saxpy.py --steps 3
python dflash_replay/dflash_replay.py
```

The [artifact guide](benchmarks/README.md) lists the workloads, dataset and model requirements, validation criteria, and commands for recording the evaluation environment. The suite was migrated from the [Triton AD benchmark tree at ba9d55b](https://github.com/vimarsh6739/triton/tree/ba9d55b13798ed69b9e305a2dcfa85942f8c012a/benchmarks).
