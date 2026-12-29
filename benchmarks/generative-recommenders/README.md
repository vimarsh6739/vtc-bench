# Generative Recommenders

The [tracker](TRACKING.md) accounts for the frozen upstream Triton definitions,
reference launches, generated derivatives and unresolved cases.

## Setup

From the repository root, use CUDA PyTorch, NumPy and the [pinned VTC
environment](../../README.md#artifact-evaluation). Leave the two checkouts
uninstalled. The runner imports one checkout per child process.

```sh
git submodule update --init -- generative-recommenders-ref generative-recommenders-vtc
# Required on the validation host with driver 575 and CUDA 12.9.
export TRITON_PTXAS_PATH=/usr/local/cuda-12.9/bin/ptxas
python run-benchmark.py generative-recommenders --list
python run-benchmark.py generative-recommenders --op jagged-reverse --check-only
python run-benchmark.py generative-recommenders --op jagged-reverse
python run-benchmark.py generative-recommenders --op broadcast-add --mode step
python run-benchmark.py generative-recommenders --op all --config all --check-only
```

Repeat `--op` or select a variant with `--config`. The first listed variant
is the default. Use `--seed`, `--dtype`, `--repetitions` and `--output PATH`
for independent runs. JSON defaults to `results/generative-recommenders/`.
Use an idle GPU for performance claims.

## Measurement

Every run checks each output and active gradient against CPU FP64 PyTorch
autograd. The first backward, a zero seed and another nonuniform backward
exercise tuning, accumulation and seed preservation. Each process fingerprints
the inputs and cotangents, checks for mutation and records the warmed Triton
launches. A missing VTC launch or mismatched shape, seed, device or software
stack fails the comparison.

The default captures the backward only, after the real forward. `--mode step`
captures forward plus backward. Both use a warmed CUDA graph and measure the
median of three trial medians from CUDA profiler events. Each trial runs five
warmups and 17 measured replays by default. Compilation, tuning, the oracle
and Python launch overhead are excluded. The graph span includes gradient
initialization, reductions, copies and any extra launches. For a single
backward pair the runner also reports the isolated kernel event, excluding
setup. A returned identity gradient may be a view on the handwritten side.
The ratio is VTC time divided by handwritten time. Lower is faster.

The Helion split API reads two GPU offsets on the host during its forward.
Its step measurement uses warmed eager CUDA events, includes those waits
and is labeled `eager-cuda-events`. Its backward remains graph-captured.
The jagged tensor single-row cases select that route on all architectures.
Multirow cases use the explicit multirow API. Launch checks include the
source file because these names recur in two different modules.
