# vtc-bench

Benchmarks for [vtc](https://github.com/EnzymeAD/vtc), a package which differentiates triton programs.

## Artifact evaluation

Install VTC in a CUDA PyTorch environment with a compatible Triton-enabled Enzyme-JAX extension. From this repository's root, with a sibling VTC checkout, run the following.

```sh
python -m pip install -e ../vtc
cd benchmarks
python saxpy/saxpy.py
python saxpy/saxpy.py --steps 3
```

The [artifact guide](benchmarks/README.md) lists the workloads, dataset and model requirements, validation criteria, and commands for recording the evaluation environment. The suite was migrated from the [Triton AD benchmark tree at ba9d55b](https://github.com/vimarsh6739/triton/tree/ba9d55b13798ed69b9e305a2dcfa85942f8c012a/benchmarks).
