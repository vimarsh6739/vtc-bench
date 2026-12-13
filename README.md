# vtc-bench

Benchmarks for [VTC](https://github.com/EnzymeAD/vtc), which differentiates Triton programs.

[Workloads](benchmarks/README.md#workloads) · [Ablations](benchmarks/README.md#ablations) · [Compiler and regression checks](benchmarks/README.md#compiler-and-regression-checks) · [Reverse-mode tape requirements](benchmarks/README.md#reverse-mode-tape-requirements)

## Artifact evaluation

Use a CUDA PyTorch environment with Triton and a compatible Triton-enabled `enzyme_ad` wheel. VTC and the custom TTIR schedules call the wheel’s `enzyme_ad.jax.enzyme_call.run_pass_pipeline` FFI directly. To use the sibling VTC checkout in `triton-dev`, start at this repository’s root.

```sh
mamba activate triton-dev
python -m pip install -e ../vtc
cd benchmarks
python saxpy/saxpy.py
python saxpy/saxpy.py --steps 3
python dflash_replay/dflash_replay.py
```

The [artifact guide](benchmarks/README.md) lists the workloads, dataset and model requirements, validation criteria, and commands for recording the evaluation environment. The suite was migrated from the [Triton AD benchmark tree at ba9d55b](https://github.com/vimarsh6739/triton/tree/ba9d55b13798ed69b9e305a2dcfa85942f8c012a/benchmarks).
