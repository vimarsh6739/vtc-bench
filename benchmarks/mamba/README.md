# Mamba reverse kernels

See the [definition inventory and validation notes](TRACKING.md). Use the
[benchmark environment](../../README.md#artifact-evaluation) with CUDA
PyTorch and the matching VTC and Enzyme wheels. Keep both Mamba trees
uninstalled. The runner imports one checkout per spawned process. The
Triton stages use neither the selective scan CUDA extension nor a model
checkpoint.

```sh
git submodule update --init -- mamba-ref mamba-vtc
python -m pip install -r benchmarks/mamba/requirements.txt
python -m unittest discover -s benchmarks/mamba
python run-benchmark.py mamba --list
python run-benchmark.py mamba --coverage
python run-benchmark.py mamba --op swiglu --check-only
python run-benchmark.py mamba --op swiglu --report results/swiglu.json
python run-benchmark.py mamba --op all --config all --check-only --report results/mamba-checks.json
```

On the RTX 5090 validation machine we set
`TRITON_PTXAS_PATH=/usr/local/cuda-12.9/bin/ptxas` and exposed one GPU with
`CUDA_VISIBLE_DEVICES`. The tested stack uses Python 3.13.13, Torch
`2.12.0a0+git0d62256`, Triton `3.9.0+git5155a9a3`, VTC `0.1.0.dev35` and
`enzyme-ad==0.0.10+vtc.315893296.716ea82b7`.

Each operator defaults to the first listed configuration. Use `--config NAME`,
`--seed 43` and `--dtype fp32`, `fp16` or `bf16` to select individual cases.
The default is FP32 and seed 42. The runner disables TF32 in both workers.
It compares each primal and active cotangent to CPU FP64 autograd using the
Liger suite's relative L2 and maximum error bounds. Inputs and cotangents
are fingerprinted. Each worker checks for mutation and repeats backward
with zero and nonuniform seeds. With `--check-only` it also checks
the results of two untimed replays of the graph or eager step used by
the timer. Unexpected Triton dispatch fails the run.

By default the runner measures **backward only**. `--phase training`
includes the forward call. The `gpu_step` metric sums all device activity
in that phase, including initialization and reductions. `backward_triton`
isolates the named reverse launch or sum of launches, even in training
mode. This excludes host latency and GPU idle gaps. Both ratios are
**VTC time divided by handwritten time**. Compare whole-step results
where the launch boundaries differ. Profiling uses warmed CUDA graphs
with resident repeated inputs after JIT and autotuning. The reported
value is the median of three medians over the middle 17 of 29 replays.
The default JSON path is `results/mamba.json`. Use a separate `--report`
for each run.

`segsum` and `segsum-varlen` accept FP32 in this suite. The handwritten
consumer uses Triton exp on the decay inputs and rejects FP16/BF16.
Their forward checks cover the three raw logs, and the backward seeds
apply to their exponentials with the segment matrix transposed. The JSON
records this convention. For packed segment sums, mapping code calls
`.item()` on CUDA offsets, so the runner profiles eager replays in both
workers. The GPU measurements exclude that host wait.

JSON reports now checkpoint the completed cases before each new
compilation. Look at `current` if a run stops mid-case and `failures`
for either worker's errors. A failed process is replaced for later
cases and still causes a nonzero exit. A successful report has
`status` equal to `complete`. Each arm includes toolchain hashes,
launch metadata, per-tensor errors and the PyTorch peak allocation
above the warmed baseline. This peak excludes driver allocations.
