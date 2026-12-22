# Flash Linear Attention

Both submodules use the [same fork](https://github.com/vimarsh6739/flash-linear-attention).
`fla-ref` holds the frozen reference. `fla-vtc` uses VTC-generated backward kernels.
The parent commit pins both revisions.

## Setup

Start in the repository root with CUDA PyTorch installed. Use the VTC,
Triton-enabled Enzyme and Triton wheels for your Python environment.
The tested stack used Python 3.13, PyTorch `2.12.0a0+git0d62256` and
Triton `3.9.0+git5155a9a3`.

```sh
git submodule update --init --recursive fla-ref fla-vtc
python -m pip install --find-links /path/to/wheels -r benchmarks/fla/requirements.txt
```

Both checkouts import as `fla`. Leave them uninstalled and select one
checkout per Python process. To inspect the integration history, run
`git -C fla-vtc log --oneline "$(git -C fla-ref rev-parse HEAD)..HEAD"`.

## Compare training operators

Run these commands from the repository root.

```sh
python run-benchmark.py fla --list              # list without running
python run-benchmark.py fla --op l2norm         # one operator
python run-benchmark.py fla                     # l2norm and chunk_gla
python run-benchmark.py fla --full              # every listed operator
```

The runner prints a table and writes `results/fla.csv`. Use `--output path.csv`
to keep a separate run. Each row compares the same operator and shape in two
sequential processes on the same GPU.

- **Time** is median forward plus backward latency in milliseconds. Speedup
  is reference time divided by VTC time. Compilation and Triton autotuning
  finish before measurement.
- **Peak MiB** is the extra memory allocated by PyTorch on CUDA during one
  training call above the baseline with inputs and output gradient resident.
- **Inputs** use the frozen FLA registry plus ten module cases. Each operator
  uses one shape, preferring `B8_T1024_H8_D64` and otherwise using its first
  registered shape. Inputs default to BF16. Seeds are fixed for inputs and
  the gradient of the first output.

The runner disables optional backend dispatch and checks for non-finite
outputs and gradients during warmup. Use FLA's tests for numerical correctness.
