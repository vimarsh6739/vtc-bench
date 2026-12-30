# EquiTriton reverse mode

This suite compares one handwritten backward with one VTC-generated
vector-Jacobian product (VJP) for spherical harmonics. The
[inventory and findings](integration.md) link every primal and its
integration commit, including the two controls and frozen source errors.
The [performance study](performance.md) compares the two compiler
versions, launch policies and low-precision accuracy.

## Setup

Run from the root of vtc-bench in the [CUDA PyTorch and VTC environment](../../README.md#artifact-evaluation).
Use Triton 3.9, the [pinned VTC version](../../requirements.txt) and
its matching Triton-enabled Enzyme wheel. The [original validation](integration.md)
used dev35. The workers import the pinned source trees directly.
No training stack or dataset is needed.

```sh
git submodule update --init -- equitriton-ref equitriton-vtc
python -m pip install -r benchmarks/equitriton/requirements.txt
python run-benchmark.py equitriton --list
python run-benchmark.py equitriton --coverage
python -m unittest discover -s benchmarks/equitriton
```

Select one CUDA device. The RTX 5090 validation host used the CUDA 12.9
assembler. Set these paths there before starting Python.

```sh
export TRITON_PTXAS_PATH=/usr/local/cuda-12.9/bin/ptxas
export TRITON_PTXAS_BLACKWELL_PATH="$TRITON_PTXAS_PATH"
```

## Check or time a case

```sh
python run-benchmark.py equitriton --op direct-2 --check-only
python run-benchmark.py equitriton --op direct-2 --rows 131 --report results/direct-2.json
python run-benchmark.py equitriton --op direct-8 --op cumulative-4 --dtype fp64 --seed 6739 --check-only
python run-benchmark.py equitriton --op all --rows 131 --check-columns --check-only --report results/columns.json
python run-benchmark.py equitriton --single-kernel --check-only
```

The default is `direct-2`, 4,099 rows, FP32 and seed 42. Select `fp32`,
`fp64`, `fp16` or `bf16` with `--dtype`. Repeat `--op` for a subset.
`--single-kernel` selects the 14 nontrivial Triton pairs. `--op all` adds
two controls. Both options accept the same shape, dtype and seed flags.

| Cases | Input and projection layout | Backward timing boundary |
| --- | --- | --- |
| `direct-1` through `direct-10` | Packed XYZ, 2ℓ+1 columns of order ℓ | One kernel adding to a fresh zeroed coordinate buffer |
| `fused-2` | Packed XYZ, nine columns for orders 0, 1 and 2 | One kernel |
| `cumulative-2` through `cumulative-4` | Three dense input vectors, one output vector per nonconstant projection through ℓ | One kernel with all three axes active |
| `direct-0` | Constant one | No-op derivative control |
| `cumulative-1` | Three coordinate vectors plus a caller-supplied constant output | Full backward GPU activity, including three PyTorch multiplies on the frozen side |

## Correctness protocol

Each checkout runs in a fresh process using the same Python interpreter
and GPU. The parent verifies the frozen revision and audits both trees.
Workers generate signed uniform coordinates and normal cotangents on CPU,
round to the selected dtype, then evaluate the independent e3nn recurrence
and PyTorch autograd on those inputs in **CPU FP64**. With at least three
rows, the first two coordinates are (0, −1, 0) and the origin. SHA-256
digests cover input values, shape, strides and dtype.

The runner checks the primal and each of dx, dy and dz. It also checks
unchanged inputs, outputs and cotangents, additive or overwrite semantics
with prefilled buffers, an exact zero-seed result and repeatability after
restoring the original seed. `--check-columns` adds a one-hot VJP for each
projection. All errors must be finite and satisfy **both** bounds below.
The denominators are the corresponding FP64 reference norms with a floor
of 1e−30.

| Dtype | ‖error‖₂ / ‖reference‖₂ | ‖error‖∞ / ‖reference‖∞ |
| --- | ---: | ---: |
| FP64 | 1e−6 | 4e−6 |
| FP32 | 3e−6 | 1e−5 |
| FP16 | 0.003 | 0.008 |
| BF16 | 0.015 | 0.04 |

The [frozen source discrepancies](integration.md#frozen-source-discrepancies)
are explicit in JSON. For `direct-8` the frozen output is checked against
its exact degree-seven term error and its discrepancy from e3nn is reported
separately. Both VJPs and the corrected fork primal are checked against
the intended degree-eight polynomial. For `cumulative-2…4` the raw VJP
error is recorded before two cotangent pointers are routed to their
mathematical channels. The permutation involves no device work.

## Timing and reports

All measurements are **backward only**. Combined reverse refers to the
AD mode. The separate user-visible forward, compilation, validation and
warmup are outside the timed interval. There is no upstream autotuner.
A warmed invocation must launch the expected Triton kernel exactly once.
The generated name must match `revdiffe<primal>`. Only the PyTorch
control permits zero Triton kernels in the frozen worker.

The default `--schedule original` reproduces the archived geometry on
both sides. Each packed program processes 64 rows, but the original
helper launches one program per row. Split kernels round their grid
up to a power of two. Two optional reverse schedules remove that padding.

* `--schedule compact` launches exactly enough programs to cover the
  rows with the original block sizes and warps on both sides.
* `--schedule tuned` uses Triton's autotuner independently for each
  raw backward. Both arms search the same 12 block-size and warp pairs.
  All hooks and zero fills still run. Only the kernel's CUDA activity
  contributes to the score. Reports include the trials and validate the
  selected grid, constants and warps against each arm's winner.
  `quantiles_us` stores Triton's comparison key in order of median,
  20th and 80th percentiles. A null value denotes an unavailable
  configuration. Inputs, seed, untuned constants and forward launches
  stay fixed.

The VTC fork's packed autograd operators use compact grids and its
nonlinear pullbacks autotune over the same 12 pairs. Explicit low-level
launches retain caller control of the grid. The paired runner uses those
launches to give both implementations the same schedule policy. Use
`tuned` for the main comparison and the other two schedules to isolate
the effects of grid size and tile selection.

```sh
for schedule in original compact tuned; do
  python run-benchmark.py equitriton --single-kernel --rows 131072 \
    --schedule "$schedule" --report "results/equitriton-$schedule.json"
done
```

The runner captures a CUDA graph, warms it five times per trial and
profiles 59 replays. It requires identical GPU activity sequences. It
takes the median duration of the named kernel in the middle 17 replays
and reports the median of three trials in microseconds. Resetting gradient
buffers and any separate seed copies are outside the single-kernel time.
For `cumulative-1` it sums **all** backward GPU activity on each side.
Neither control should contribute to aggregate speed comparisons.

The JSON defaults to `results/equitriton-check.json` or
`results/equitriton.json`. Use `--report` for separate runs. It records
source revisions and dirtiness, versions, GPU, seed, dtype and shape,
input and output hashes, launch grid, constexpr arguments, kernel name,
registers, spills, TTIR atomic and seed-clear counts, binary hash, error
metrics, trial times and `vtc_over_ref`. A ratio above one means a slower
generated VJP. Failed checks return nonzero and leave diagnostics in the
report. The runner only publishes ratios for successful, matched pairs.
