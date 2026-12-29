# NeMo Speech compiler measurements

The unit for a kernel ratio is **one backward Triton launch per arm**.
The 58 matched cases exercise ten distinct primals. Seven of those
primals have at least one direct kernel comparison, for 35 kernel
measurements. All 58 cases also measure a complete backward and a
forward + backward. The other 23 cases include multiple kernels or
meaningful work outside Triton, such as the chunked projection GEMMs.
The tables report VTC time divided by frozen NeMo time. Smaller is
better. A geometric mean weights configurations equally.

## Controls

The first two warmed runs at the [NeMo merge](https://github.com/vimarsh6739/vtc-bench/commit/6600cecf243f8f0c46b377796da15d21f9121a57)
used the exact Liger dev35 compiler before the NeMo compiler changes.
Across the original 53 cases both arms passed. The geometric mean was
**1.628×** for the 30 backward kernel pairs, **1.875×** for the 53
backward phases and **1.607×** for the 53 forward + backward phases.
Eight kernel pairs were below 1. The expanded workload adds four
larger RNN-T cases and a multi-warp CTC case. Compare like case sets.

| Series | vtc-bench | VTC | Speech caller |
| --- | --- | --- | --- |
| Baseline | [b6c0313](https://github.com/vimarsh6739/vtc-bench/commit/b6c03130609304fa4e8e1b12b14a9189efdc15fe) | [dev35](https://github.com/EnzymeAD/vtc/commit/9f3c7a7a42b4f1248d115b84fbab195eb7f0dc9f) | [57ec2135b](https://github.com/vimarsh6739/Speech/commit/57ec2135bcf594927696050ad2f0bc85b17d480f) |
| Compiler | Same | [dev36](https://github.com/EnzymeAD/vtc/commit/498a26431f5272f0a7b63d1fc2cf5882a9b8dd68) | Same |
| Combined | [33e6eef](https://github.com/vimarsh6739/vtc-bench/commit/33e6eef7c72ed7d1163f2fc2b40765b128734446) | dev36 | [decfc152f](https://github.com/vimarsh6739/Speech/commit/decfc152f0c58c33db817fb6030367cf365ed99c) |

The [handwritten checkout](https://github.com/NVIDIA-NeMo/Speech/tree/f7475d248b74d24d84f6304e2ae7d839e979d884)
is frozen. The [Enzyme-JAX changes](https://github.com/EnzymeAD/Enzyme-JAX/compare/315893296f94e125e106e6e510394e4035d81911...7cc764483a116697d32f2929021ee162d76a6cbe)
use the same [Enzyme revision](https://github.com/EnzymeAD/Enzyme/commit/716ea82b77f0c50e781ba0663666d555727670ce).
The wheel build commits are [7ea1d8196](https://github.com/EnzymeAD/Enzyme-JAX/commit/7ea1d8196c7ca4d61a088a95c82e062f28e46fc1)
and [12707fdf9](https://github.com/EnzymeAD/Enzyme-JAX/commit/12707fdf935563250059971feeb1778bcf1d1c49).
The two [Speech changes](https://github.com/vimarsh6739/Speech/compare/57ec2135bcf594927696050ad2f0bc85b17d480f...decfc152f0c58c33db817fb6030367cf365ed99c)
share detached target values in KL and paired projection. Only
the combined series includes these changes.

## Dev36 on a shared device

The six runs used baseline, compiler, combined, combined, compiler,
baseline order. Each cell below is the geometric mean over configurations
of the median paired ratio from two runs. For each run the benchmark
takes the median of three CUDA graph measurements per arm. Each group
warms up with five replays and uses the central 17 of 59 recorded
replays. Compilation and tuning are outside the graphs. The seed is 42.

| Scope | Cases | Baseline | Compiler | Combined | Combined below 1× in both runs |
| --- | ---: | ---: | ---: | ---: | ---: |
| One backward kernel | 35 | 1.779× | 1.096× | 0.985× | 11 |
| Full backward | 58 | 1.989× | 1.544× | 1.425× | 8 |
| Forward + backward | 58 | 1.713× | 1.383× | 1.298× | 8 |

The combined median kernel ratio was **1.153×**. CTC and subsampling
account for most of the cases below parity. The full backward remains
more expensive than the individual kernel results suggest, especially
for chunked projection and ragged attention.

All 137 reference launch sites had identical executable sections
across series. The generated forward code also matched on all 58
cases. The compiler changed 44 backward launch sequences or binaries.
Changing only the caller on dev36 changed 15. Input, precision and
protocol checks are part of [summarize.py](summarize.py).

Other compute processes were active in 31–53 one-second samples per
run. Median sampled SM clocks during our GPU work ranged from 2,655
to 2,812 MHz. Treat the near-parity geometric mean and small
differences as provisional.

## What changed in the generated kernels

The [stepwise trials](TRACKING.md#isolated-compiler-experiments) isolate
individual rewrites. The table below compares compiled kernels for the
expanded baseline and combined cases. Counts describe static operations
and compiler resource reports. A spill count alone cannot predict
latency.

| Case | Dev35 | Dev36 with updated caller | Explanation |
| --- | ---: | ---: | --- |
| RNN-T loss FP64, reverse loops | 3 | 2 | Invert a circular lane shift directly. Avoid reducing a vector once per source lane. |
| CTC large BF16, reverse loops | 6 | 4 | Only lane zero of each clamped predecessor needs a sum. Gather the rest. |
| KL large BF16, atomic sites | 2 | 0 | Use a checked, already keyed row stride to bound a grid axis. Rounding 127 × 33 to 128 × 64 loses the single-writer proof. |
| KL FP64, registers / spills | 255 / 158 | 174 / 0 | Reuse detached targets and recognize FP64 log-softmax. |
| Selected log probabilities FP64, reductions | 4 | 2 | The saved shifted log has no seed. Detach the common maximum only on matching uses. |
| Paired projection, production scratch bytes per program | 596,736 | 299,520 | Match two independent online normalizations in one loop and reuse projected logits. |
| Paired projection, chunked FP32 spills | 4,686 | 1,580 | The updated caller avoids two redundant projection dots. |
| Projection, chunked FP32 spills | 4,826 | 4,464 | Eliminate cancelling maximum derivatives in local and inlined log-sum-exp. |

The FP16 and BF16 selected-score reverses can combine a dense row
update and up to two scalar contributions in registers. A guard retains
the original atomics for an unconstrained off-row index. The generated
code still contains these sites. Counting atomic instructions in
the binary would miss the change in executed work. Collision order,
rounding and skipped rows have separate CUDA tests.

## Accuracy and regressions

The compiler-only and combined builds both passed **58/58** paired
checks at seed 42. Every result and active cotangent was checked against
CPU FP64 PyTorch, including nonuniform upstream gradients, zero seeds,
repeat calls and input preservation. The largest VTC relative errors
across outputs and gradients in the combined checks were as follows.

| Precision | Relative L2 | Relative maximum |
| --- | ---: | ---: |
| FP64 | 8.60e-16 | 1.78e-15 |
| FP32 | 7.23e-7 | 8.99e-7 |
| TF32 | 8.21e-4 | 1.11e-3 |
| FP16 | 7.09e-4 | 8.64e-4 |
| BF16 | 2.95e-3 | 5.20e-3 |

Three independent [reference diagnostics](README.md#reference-diagnostics)
still fail the frozen arm and pass VTC. All three stay outside timing.
The handwritten gradient misses one of two coincident contributions
in `rnnt-logprobs/collision`. The two long reductions exhibit FP32
cancellation in `ctc/wide` and `rnnt-loss/large-fp32`. See the
[reproducers](TRACKING.md#dev36-validation).

All 124 Triton lit tests and 147 VTC raw launch tests passed. All
180 VTC tests passed with both editable and wheel installations, with
no CUDA skips. Replaying 77 archived FLA compiler inputs from 38
definitions changed four optimized TTIR programs and zero executable
sections. The replay held the input IR, pass options and target fixed.

The dev36 [Liger regression suite](../liger/README.md) passed 37
standard BF16 checks and 37 small checks each for FP16 and FP32.
FP32 used the documented compact MLP setting. Each pair had matching
inputs and passed the zero-seed check.

## Reproduction

The recorded runs used Linux, RTX 5090 (SM120), driver 575.57.08,
CUDA 12.9, ptxas 12.9.86, Python 3.13.13, PyTorch 2.12.0a0+git0d62256,
Triton 3.9.0+git5155a9a3 and OmegaConf 2.3.1. Use the same CUDA device
for every series. Keep GPU clocks at their normal settings and avoid
other GPU work during timing. Start in an empty directory with the
PyTorch and Triton environment active and the [build prerequisites](https://github.com/EnzymeAD/vtc/blob/498a26431f5272f0a7b63d1fc2cf5882a9b8dd68/README.md#install)
available. The wheel build requires access to both repositories.

```bash
set -eu
root="$PWD"
export CUDA_VISIBLE_DEVICES=0
export TRITON_PTXAS_PATH="$CUDA_HOME/bin/ptxas"
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 JAX_PLATFORMS=cpu
for version in 35 36; do
  case "$version" in
    35) pin=9f3c7a7a42b4f1248d115b84fbab195eb7f0dc9f ;;
    36) pin=498a26431f5272f0a7b63d1fc2cf5882a9b8dd68 ;;
  esac
  git clone https://github.com/EnzymeAD/vtc.git "vtc$version"
  git -C "vtc$version" checkout --detach "$pin"
  python -m venv --system-site-packages "env$version"
  py="$root/env$version/bin/python"
  "$py" "vtc$version/scripts/install_enzyme.py"
  "$py" -m pip install --no-build-isolation "./vtc$version" omegaconf==2.3.1
done
for tree in control updated; do
  case "$tree" in
    control) pin=b6c03130609304fa4e8e1b12b14a9189efdc15fe ;;
    updated) pin=33e6eef7c72ed7d1163f2fc2b40765b128734446 ;;
  esac
  git clone https://github.com/vimarsh6739/vtc-bench.git "$tree"
  git -C "$tree" checkout --detach "$pin"
  git -C "$tree" submodule update --init -- nemo-ref nemo-vtc
done
nemo_run() (
  cd "$root/$1"
  export TRITON_CACHE_DIR="$root/cache-$2"
  py="$root/env$2/bin/python"
  shift 2
  "$py" run-benchmark.py nemo --op all --config all "$@"
)
nemo_run control 35 --check-only --output-dir "$root/check-baseline"
nemo_run control 36 --check-only --output-dir "$root/check-compiler"
nemo_run updated 36 --check-only --output-dir "$root/check-combined"
# Each timing invocation does its own correctness and graph replay checks.
nemo_run control 35 --phase both --output-dir "$root/b1"
nemo_run control 36 --phase both --output-dir "$root/c1"
nemo_run updated 36 --phase both --output-dir "$root/u1"
nemo_run updated 36 --phase both --output-dir "$root/u2"
nemo_run control 36 --phase both --output-dir "$root/c2"
nemo_run control 35 --phase both --output-dir "$root/b2"
python updated/benchmarks/nemo/summarize.py --series baseline b1 b2 \
  --series compiler c1 c2 --series combined u1 u2 > comparisons.csv
```

For a single case from the updated benchmark checkout with dev36
installed, run `python run-benchmark.py nemo --op rnnt-loss --config fp64 --check-only`
and then `python run-benchmark.py nemo --op rnnt-loss --config fp64 --phase both`.
The [upstream test commands](UPSTREAM.md) use the full ASR stack.
