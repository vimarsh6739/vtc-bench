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
| Baseline | [41c847d](https://github.com/vimarsh6739/vtc-bench/commit/41c847d4b24e61754559364c92bc2f2901665b5c) | [dev35](https://github.com/EnzymeAD/vtc/commit/9f3c7a7a42b4f1248d115b84fbab195eb7f0dc9f) | [57ec2135b](https://github.com/vimarsh6739/Speech/commit/57ec2135bcf594927696050ad2f0bc85b17d480f) |
| Compiler | Same | [dev38](https://github.com/EnzymeAD/vtc/commit/63577cc67a7226302efb44e7ead15c5ba1355f87) | Same |
| Combined | [063dbec](https://github.com/vimarsh6739/vtc-bench/commit/063dbec67c2451fa43985bbe1bdadd865d58d6f6) | dev38 | [decfc152f](https://github.com/vimarsh6739/Speech/commit/decfc152f0c58c33db817fb6030367cf365ed99c) |

The [handwritten checkout](https://github.com/NVIDIA-NeMo/Speech/tree/f7475d248b74d24d84f6304e2ae7d839e979d884)
is frozen. The [Enzyme-JAX changes](https://github.com/EnzymeAD/Enzyme-JAX/compare/315893296f94e125e106e6e510394e4035d81911...8541ed3ef74204fa9d8e2dc60545b91bc6394310)
use the same [Enzyme revision](https://github.com/EnzymeAD/Enzyme/commit/716ea82b77f0c50e781ba0663666d555727670ce).
The wheel build commits are [7ea1d8196](https://github.com/EnzymeAD/Enzyme-JAX/commit/7ea1d8196c7ca4d61a088a95c82e062f28e46fc1)
and [906afc7f3](https://github.com/EnzymeAD/Enzyme-JAX/commit/906afc7f36e85f09b6d308b59cc4c7dc35cfbea2).
The [VTC frontend changes](https://github.com/EnzymeAD/vtc/compare/9f3c7a7a42b4f1248d115b84fbab195eb7f0dc9f...63577cc67a7226302efb44e7ead15c5ba1355f87) enable the new proofs and pass options.
The two [Speech changes](https://github.com/vimarsh6739/Speech/compare/57ec2135bcf594927696050ad2f0bc85b17d480f...decfc152f0c58c33db817fb6030367cf365ed99c)
share detached target values in KL and paired projection. Only
the combined series includes these changes.

The [benchmark requirements](../../requirements.txt) keep dev35 for
joint evaluation of the other suites. To select dev38 explicitly, use
the [isolated environments below](#reproduction).

## Dev38 results

The six runs used baseline, compiler, combined, combined, compiler,
baseline order. The Dev35, Compiler and Combined columns give geometric
means over configurations. Each configuration contributes its median
paired ratio from two runs. For each run the benchmark takes the
median of three CUDA graph measurements per arm. Each group
warms up with five replays and uses the central 17 of 59 recorded
replays. Compilation and tuning are outside the graphs. The seed is 42.

| Scope | Cases | Dev35 | Compiler | Combined | Combined median | Below 1× both runs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| One backward kernel | 35 | 1.771× | 1.046× | 0.916× | 1.118× | 13 |
| Full backward | 58 | 1.965× | 1.360× | 1.213× | 1.165× | 12 |
| Forward + backward | 58 | 1.676× | 1.249× | 1.140× | 1.135× | 12 |

The compiler alone cut generated kernel time by **41.1%**. With the
two caller changes the reduction was **48.4%**. These percentages
compare each VTC median directly with the dev35 median for the same
case, then take the geometric mean of those time ratios. The
corresponding reductions for full backward were 31.1% and 38.6%.
The frozen arm's geometric mean time changed by less than 0.6% across
all three scopes.

**Most kernels are still slower.** The 13 wins come from five
subsampling cases, three CTC cases, two standalone KL cases, two
selected log-probability cases and the FP64 RNN-T loss. Giving each
of the seven operators equal weight gives 1.669×, 1.029× and 0.913×.
Subsampling was already fast on dev35. Without its five cases, the
other 30 kernel ratios have geometric means of 2.229×, 1.211× and
1.039×. The headline includes all 35.

### Results by operator

Each kernel column includes only the single-kernel pairs. The last
two columns include every configuration of the operator. A step is
forward + backward on the device.

| Operator | Kernel pairs | Dev35 kernel | Compiler kernel | Combined kernel | Combined backward | Combined step |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ctc` | 4 | 1.456× | 0.690× | 0.692× | 0.989× | 1.006× |
| `depthwise` | 0 | — | — | — | 0.905× | 0.935× |
| `packed-depthwise` | 0 | — | — | — | 1.419× | 1.319× |
| `rel-pos` | 0 | — | — | — | 1.679× | 1.510× |
| `rnnt-joint` | 3 | 1.157× | 1.143× | 1.142× | 1.091× | 1.048× |
| `rnnt-joint-kl` | 4 | 1.921× | 1.803× | 1.191× | 1.178× | 1.141× |
| `rnnt-kl` | 7 | 2.593× | 1.576× | 1.032× | 1.474× | 1.245× |
| `rnnt-logprobs` | 7 | 2.104× | 1.075× | 1.074× | 1.529× | 1.215× |
| `rnnt-loss` | 5 | 4.595× | 1.168× | 1.172× | 1.215× | 1.149× |
| `subsampling` | 5 | 0.444× | 0.434× | 0.433× | 0.813× | 0.930× |

### Selected backward kernel times

Times are separate medians in microseconds. The NeMo column uses
the combined runs. The ratio uses the median of the paired ratios.

| Case, µs | NeMo | Dev35 | Compiler | Combined | Combined / NeMo |
| --- | ---: | ---: | ---: | ---: | ---: |
| `rnnt-loss/fp32` | 4.67 | 16.54 | 5.73 | 5.73 | 1.226× |
| `rnnt-loss/fp64` | 437.88 | 5,246.42 | 399.83 | 400.58 | 0.915× |
| `ctc/large-bf16` | 160.85 | 1,535.49 | 196.34 | 196.90 | 1.224× |
| `ctc/bf16` | 12.51 | 9.66 | 7.09 | 7.09 | 0.566× |
| `rnnt-kl/large-bf16` | 33.97 | 193.57 | 72.02 | 31.22 | 0.919× |
| `rnnt-logprobs/large-bf16` | 17.66 | 66.08 | 16.72 | 16.70 | 0.946× |
| `rnnt-joint-kl/atomic` | 29.92 | 58.70 | 54.88 | 35.98 | 1.203× |
| `subsampling/tf32` | 12.03 | 4.82 | 4.85 | 4.85 | 0.403× |

All 137 frozen launch sites and all 58 generated forward sequences
had the same launch geometry and executable sections across series.
The compiler changed the backward code or launch geometry on 47
cases. Updating only the caller on dev38 changed 15, all in the two
KL operators. The [comparison reader](summarize.py) verifies inputs,
revisions, launch metadata, protocol and device. CUBIN hashes must
agree across repeats within a series.

### Repeatability

The two kernel geometric means in time order were 1.7664× and 1.7745×
for the baseline, 1.0459× and 1.0462× for the compiler and 0.9162× and
0.9168× for the combined build. The median spread in the combined
kernel ratio was 0.09% and the maximum was 1.88%. Spread is the larger
paired ratio divided by the smaller, minus one.

The shared GPU ran at default clocks. The median SM clock sampled
during benchmark work ranged from 2,587 to 2,595 MHz. Other compute
processes showed activity in 40 of 379 one-second samples, including
36 during the first baseline and four during the second combined run.
The largest variation was the baseline full backward for
`rnnt-joint/chunks`. The two paired ratios were 8.83× and 4.30×.
A sample near the first generated measurement showed 95% other SM
activity. Both measurements remain in the tables. Small differences
and any individual phase outliers warrant another check on an
exclusive GPU.

For a sensitivity check we ran three additional comparisons across
all 58 cases in baseline, combined, baseline order. We selected the
first two runs per series with no sampled activity from other compute
processes. This criterion selected runs 6 and 9 for baseline, 2 and 5
for compiler and 3 and 8 for combined. The six qualifying
runs included 347 one-second samples. In baseline, compiler
and combined order, the kernel geometric means were 1.776×, 1.046×, 0.916×.
The backward means were 1.974×, 1.360×, 1.214× and the step means were
1.682×, 1.249×, 1.141×. These are overlapping subsets of the
runs, with different ordering. The samples cannot rule out brief
interference between readings.

## What changed in the generated kernels

The [stepwise trials](TRACKING.md#isolated-compiler-experiments) isolate
individual rewrites. The tables below compare the same configured launches across
the original baseline and the combined builds. Counts describe static operations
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

The [next changes](TRACKING.md#fp32-projection-scheduling) split
large IEEE FP32 contractions into a loop with the original accumulation
order. Each iteration uses 16 contraction coordinates. Smaller tiles
reduce live state and allow more registers per thread for these launches.
The [recurrence and normalization changes](TRACKING.md#recurrence-and-normalization-experiments)
reuse primal exponentials in existing storage and remove a vanishing
normalization correction in symmetric KL. The [attention change](TRACKING.md#masked-attention)
omits a cancelling maximum derivative only if the outputs keep the same
normalization on every observed row.

| Case | Resource | Dev35 | Dev36 | Dev38 | NeMo |
| --- | --- | ---: | ---: | ---: | ---: |
| Projection, chunked FP32 | Spills | 4,826 | 4,464 | 274 | 1,190 |
| Paired projection, chunked FP32 | Spills | 4,686 | 1,580 | 28 | 376 |
| Projection, production | Spills | 512 | 302 | 252 | 0 |
| Paired projection, production | Spills | 132 | 48 | 48 | 0 |
| KL, large BF16 | Registers | 110 | 102 | 72 | 72 |
| KL, FP64 | Registers | 255 | 174 | 135 | 136 |
| RNN-T loss, FP64 | Registers | 64 | 52 | 42 | 46 |

For selected log probabilities in FP16 and BF16, the code combines a
dense update with two scalar contributions in registers. If an index
can escape its row a guard preserves the original atomics. The binary
therefore still contains atomic instructions. The hardware counters
below measure how often this path executes. Collision order, rounding
and skipped rows have separate CUDA tests.

## Remaining bottlenecks

The largest excess times in the combined backward phases were the
plain production projection (+312 µs), ragged packed attention
(+248 µs) and the paired production projection (+166 µs). For
single kernels the largest gap was multi-warp CTC (+36 µs).
These are per-call differences. The suite does not assign model
frequencies to the cases.

### CUDA events

The [event report](README.md#comparing-repeated-runs) separates
Triton, fills, CUDA copies and other events such as GEMMs, casts and
reductions. Triton columns sum median event durations and give launch
counts in parentheses. Gaps, overlap and separate medians can make the
event sums differ from the independently measured phase duration.

| Case, µs | NeMo phase | NeMo Triton | VTC phase | VTC Triton | VTC fill + copy | VTC other |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rnnt-joint/production` | 159.65 | 19.87 (1) | 471.32 | 323.59 (1) | 6.61 | 137.78 |
| `rnnt-joint-kl/production` | 286.96 | 12.32 (1) | 452.61 | 165.38 (1) | 8.54 | 273.65 |
| `rnnt-joint/chunks` | 278.61 | 209.22 (3) | 165.22 | 73.62 (3) | 7.62 | 56.77 |
| `rnnt-joint-kl/chunks` | 212.42 | 79.65 (3) | 207.55 | 49.20 (3) | 13.68 | 92.71 |
| `rel-pos/ragged` | 154.11 | 49.84 (3) | 402.48 | 296.61 (4) | 7.89 | 91.23 |
| `rel-pos/bf16` | 87.60 | 21.12 (3) | 193.95 | 118.02 (3) | 7.86 | 59.66 |
| `rel-pos/fp32` | 73.17 | 35.23 (3) | 44.42 | 7.86 (1) | 7.63 | 23.12 |
| `ctc/large-bf16` | 162.77 | 160.85 (1) | 203.72 | 196.90 (1) | 1.26 | 4.37 |
| `rnnt-kl/large-bf16` | 33.97 | 33.97 (1) | 47.57 | 31.22 (1) | 15.97 | 0.00 |
| `rnnt-logprobs/large-bf16` | 17.66 | 17.66 (1) | 24.86 | 16.70 (1) | 7.84 | 0.00 |
| `packed-depthwise/width32` | 22.85 | 8.29 (2) | 43.15 | 14.26 (1) | 3.34 | 21.20 |

Across the 58 backward cases, NeMo makes 79 Triton calls and
the generated implementation makes 69. The latter also has 256
fills, 46 CUDA copies and 429 other events, compared with 195, 14
and 310. Compiler changes removed 15 copies from the dev35 run.
Six of the 13 single-kernel wins disappear in the full backward.

### Measured device work

For 18 cases, a separate Nsight Compute run captured one warmed
backward per arm. The [counter reader](summarize_counters.py) matched
each capture to the corresponding unprofiled timing, including the
complete launch metadata and CUBIN hashes. Each column sums only the
Triton calls. The dev36 column uses the updated caller. Local sectors
sum local loads and stores. Atomic and reduction sectors are requests
to global memory. These L1TEX counters give neither DRAM traffic nor
elapsed time.

| Case | Counter | NeMo | Dev35 | Updated dev36 | Compiler | Combined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ctc/large-bf16` | Warp instructions | 475,860 | 8,978,687 | 539,871 | 539,855 | 539,855 |
| `rnnt-loss/fp64` | Warp instructions | 465,283 | 5,921,268 | 634,480 | 428,250 | 428,250 |
| `rnnt-joint/chunked` | Local sectors | 304,416 | 1,073,216 | 967,776 | 33,120 | 33,120 |
| `rnnt-joint-kl/chunked` | Local sectors | 160,848 | 3,613,636 | 1,566,212 | 2,709,832 | 8,640 |
| `rnnt-joint/production` | Local sectors | 0 | 472,392 | 222,384 | 193,008 | 193,008 |
| `rel-pos/ragged` | Local sectors | 18,816 | 666,732 | 666,732 | 394,796 | 394,796 |
| `rnnt-kl/large-bf16` | Atomic + reduction sectors | 0 | 5,249,300 | 0 | 0 | 0 |
| `rnnt-logprobs/large-bf16` | Atomic + reduction sectors | 0 | 2,410,715 | 0 | 0 | 0 |
| `ctc/large-bf16` | Atomic + reduction sectors | 6,909 | 29,911 | 29,911 | 29,911 | 29,911 |
| `rnnt-joint/production` | Atomic + reduction sectors | 387 | 135,432 | 135,432 | 135,432 | 135,432 |

### Next experiments

1. **Parallelize the vocabulary reverse.** The BF16 production-width
   cases use 264 rows per half, hidden size 640 and 1,025 classes.
   The plain projection runs 3 generated programs versus 27 handwritten.
   The paired variant runs 9 versus 81. The primal traverses vocabulary
   tiles inside the program, leaving little parallel work for the GPU.
   The plain reverse reserves 603,648 bytes of scratch per program and
   issues 135,432 atomic or reduction sectors. The handwritten
   kernel uses no scratch and issues 387 such sectors. The two versions
   execute the same 138,240 tensor instructions. The generated kernel
   also accesses 193,008 local sectors, compared with zero for NeMo.
   Test whether partial replay or distributing work over vocabulary
   tiles using the normalizer can shorten live ranges. Simply marking the final
   [normalizer as saved](TRACKING.md#fused-rnn-t-vocabulary-projection)
   left the dot loop in place. Separately, prove unique ownership of
   the chunk's logit gradient without specializing the dynamic row count.
2. **Preserve deterministic attention while exposing parallelism.**
   The ragged case uses four ordered generated calls of eight programs.
   NeMo uses three calls of 32. Almost the entire phase gap is in those
   Triton calls. The masked shift rewrite cut the time from 521.48 to
   402.48 µs. The current implementation orders updates across calls
   for determinism. Test fixed-order partial reductions and measure
   spill traffic. Keep the 13-frame control, where VTC already wins
   with a single launch.
3. **Separate true collisions in CTC.** The large BF16 grid has just
   four programs. Even after removing the repeated gather reductions,
   the kernel is 1.224× NeMo time. It uses 263,680 bytes of scratch per
   program. The counter gap suggests checking which log-probability
   updates must accumulate across repeated labels. Keep the packed gaps,
   repeated labels and infeasible paths in the [accuracy checks](TRACKING.md#packed-ctc).
4. **Avoid redundant initialization only with a coverage proof.**
   In large BF16 KL, two fills take 15.97 µs. A single fill takes
   7.84 µs for selected log probabilities. Both kernels beat NeMo
   before those fills. A compiler path for fresh gradients could
   explicitly write zeros on skipped rows, allowing the caller to
   allocate uninitialized memory. The current `zeroed_grad_args`
   contract requires actual zeros. Accumulation into existing buffers
   must still work.
5. **Review the packed-convolution caller.** In the width-32 case,
   the generated Triton work accounts for 14.26 µs of the 43.15 µs
   phase. Scans, conversions and reductions contribute to the 21.20 µs
   of other GPU events. Profile the deterministic window layout and
   its postprocessing separately from the reverse kernel.

## Accuracy and regressions

Dev35 and dev38 each passed **58/58** paired checks with both caller
revisions at seed 42. Each arm independently checked its forward outputs
and all active gradients against CPU FP64 PyTorch autograd, with
nonuniform upstream gradients, zero seeds, repeated calls and input
preservation. The updated caller on dev38 also passed **58/58** at
seed 123. These are the largest errors across outputs and gradients
at the timing seed, using the updated caller and dev38.

| Precision | Relative L2 | Relative maximum |
| --- | ---: | ---: |
| FP64 | 8.6e-16 | 1.78e-15 |
| FP32 | 7.23e-7 | 8.99e-7 |
| TF32 | 0.000821 | 0.00111 |
| FP16 | 0.000709 | 0.000864 |
| BF16 | 0.00295 | 0.0052 |

At seed 2027, both arms passed 57/58. Both failed the TF32
subsampling case, also reproduced on dev35. Two valid ReLU inputs
change sign when the first dot uses the high ten fraction bits.
[The diagnostic](TRACKING.md#tf32-relu-boundary) isolates this
sensitivity. The full-input check and its limits remain unchanged.

Three separate [reference diagnostics](README.md#reference-diagnostics)
fail on the frozen arm and pass VTC at seed 42. All three stay outside
timing. The handwritten gradient misses a coincident contribution in
`rnnt-logprobs/collision`. The long reductions in `ctc/wide` and
`rnnt-loss/large-fp32` exhibit FP32 cancellation. See the
[reproducers](TRACKING.md#dev36-validation).

All 130 Triton compiler tests and 159 raw VTC launch tests passed.
All 192 VTC tests passed with both editable and wheel installations,
with no CUDA skips. All 14 [JVP comparisons](../jvp/) passed FP64 on
both arms. Replaying 77 archived FLA compiler inputs from 38 definitions
with each build's fast-math pipeline changed four optimized TTIR
programs and zero executable sections.

Two fresh offline installations of the dev35 and dev38 wheel pairs
each passed all 58 checks with the updated caller at seed 42. The
deterministic cases gave identical error reports. Across 968 relative
L2 errors, the largest difference from the first checks was 6.45e-8.

The [ASR tests](UPSTREAM.md) on dev38 passed **766 tests**, including
the 12 production tile checks and the 21 non-current-device checks run
separately on two GPUs. One packed-attention test needs 64 GiB on a
single GPU. It remains unverified. The [large-stride probe](repro/large_offsets.py)
crossed 2³¹ elements with relative L2 error of 2.42e-7 on the VTC arm.

All 37 [Liger comparisons](../liger/) passed in each of three runs,
using standard BF16, small FP16 and small FP32 with the compact MLP.
The 111 checks used the same inputs as dev36 and included zero-seed
checks on the generated derivatives. To repeat them, initialize the
Liger submodules and run the following from the benchmark root.

```sh
git submodule update --init -- liger-ref liger-vtc
python run-benchmark.py liger --full --check-only
python run-benchmark.py liger --full --check-only --small --dtype fp16
python run-benchmark.py liger --full --check-only --small --dtype fp32 --compact-mlp
```

## Earlier dev36 runs

These earlier [control](https://github.com/vimarsh6739/vtc-bench/commit/b6c03130609304fa4e8e1b12b14a9189efdc15fe) and [updated](https://github.com/vimarsh6739/vtc-bench/commit/33e6eef7c72ed7d1163f2fc2b40765b128734446) runs used [VTC dev36](https://github.com/EnzymeAD/vtc/commit/498a26431f5272f0a7b63d1fc2cf5882a9b8dd68) with the same ratio definitions.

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

Another six-run comparison on the other RTX 5090 recorded no
other compute activity in 623 one-second samples. The 35 kernel ratios
were 1.772×, 1.097× and 0.984×. The combined median was 1.155×,
with 11 pairs below 1 in both runs. The full backward ratios were
1.978×, 1.519× and 1.440×. One compiler-only FP16 paired projection
phase varied by 2.27× across repeats. It stays in these summaries.
Use the dev38 measurements above for the current results.

## Reproduction

The recorded runs used Linux, RTX 5090 (SM120), driver 575.57.08,
CUDA 12.9, ptxas 12.9.86, Python 3.13.13, PyTorch 2.12.0a0+git0d62256,
Triton 3.9.0+git5155a9a3 and OmegaConf 2.3.1. Use the same CUDA device
for every series. Keep GPU clocks at their normal settings and avoid
other GPU work during timing. Start in an empty directory with the
PyTorch and Triton environment active and the [build prerequisites](https://github.com/EnzymeAD/vtc/blob/63577cc67a7226302efb44e7ead15c5ba1355f87/README.md#install)
available. The wheel build requires access to both repositories.

```bash
set -eu
root="$PWD"
export CUDA_VISIBLE_DEVICES=0
export TRITON_PTXAS_PATH="$CUDA_HOME/bin/ptxas"
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 JAX_PLATFORMS=cpu
for version in 35 38; do
  case "$version" in
    35) pin=9f3c7a7a42b4f1248d115b84fbab195eb7f0dc9f ;;
    38) pin=63577cc67a7226302efb44e7ead15c5ba1355f87 ;;
  esac
  git clone https://github.com/EnzymeAD/vtc.git "vtc$version"
  git -C "vtc$version" checkout --detach "$pin"
  python -m venv --system-site-packages "env$version"
  py="$root/env$version/bin/python"
  XDG_CACHE_HOME="$root/build-$version" "$py" "vtc$version/scripts/install_enzyme.py" -- --jobs=3
  "$py" -m pip install "./vtc$version" omegaconf==2.3.1
done
for tree in control updated; do
  case "$tree" in
    control) pin=41c847d4b24e61754559364c92bc2f2901665b5c ;;
    updated) pin=063dbec67c2451fa43985bbe1bdadd865d58d6f6 ;;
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
nemo_run control 38 --check-only --output-dir "$root/check-compiler"
nemo_run updated 38 --check-only --output-dir "$root/check-combined"
# Each timing invocation does its own correctness and graph replay checks.
nemo_run control 35 --phase both --output-dir "$root/b1"
nemo_run control 38 --phase both --output-dir "$root/c1"
nemo_run updated 38 --phase both --output-dir "$root/u1"
nemo_run updated 38 --phase both --output-dir "$root/u2"
nemo_run control 38 --phase both --output-dir "$root/c2"
nemo_run control 35 --phase both --output-dir "$root/b2"
python updated/benchmarks/nemo/summarize.py --series baseline b1 b2 \
  --series compiler c1 c2 --series combined u1 u2 > comparisons.csv
python updated/benchmarks/nemo/summarize.py --events --series baseline b1 b2 \
  --series compiler c1 c2 --series combined u1 u2 > events.csv
```

To repeat the extra checks, use
`nemo_run updated 38 --check-only --seed 123 --output-dir "$root/seed123"`.
Seed 2027 has the [known TF32 discrepancy](TRACKING.md#tf32-relu-boundary).
The separate `--diagnostics` suite also exits nonzero for the three
known failures in the frozen reference.

For a single case from the updated benchmark checkout with dev38
installed, run `python run-benchmark.py nemo --op rnnt-loss --config fp64 --check-only`
and then `python run-benchmark.py nemo --op rnnt-loss --config fp64 --phase both`.
The [upstream test commands](UPSTREAM.md) use the full ASR stack.

### Hardware counters

Use the [counter probe](repro/counters.py) from the current main checkout
to profile a warmed backward separately from benchmark timing. The
probe checks the profiled gradients against the same FP64 reference.
It uses a start/stop range after the initial, warmed, zero and repeated
calls. Each arm runs in its own process. Within the range use the recorded
Triton names to exclude any extra PyTorch scatter events. GEMMs,
fills, copies and reductions outside Triton still count in the normal
phase timing.

On the machine above, Nsight Compute 2025.2.1 worked with the installed
driver. The default 2026.1 executable reported a driver incompatibility.
After the setup above, start in the directory with
`control`, `updated` and the two virtual environments.

```bash
probe="$root/tools/benchmarks/nemo/repro/counters.py"
mkdir -p "$(dirname "$probe")"
git -C "$root/updated" show 819f5c683ae5a7cf597ba4cf77926d095132f95f:benchmarks/nemo/repro/counters.py > "$probe"
ncu_bin=/opt/nvidia/nsight-compute/2025.2.1/ncu
metrics=sm__inst_executed.sum,sm__inst_executed_pipe_tensor.sum
metrics+=,sm__warps_active.avg.pct_of_peak_sustained_active
metrics+=,sm__issue_active.avg.pct_of_peak_sustained_active
for action in local_op_ld local_op_st global_op_ld global_op_st global_op_red global_op_atom; do
  metrics+=",l1tex__t_sectors_pipe_lsu_mem_${action}.sum"
done
cases=(
  rnnt-loss/{fp32,fp64} ctc/large-bf16
  rnnt-logprobs/{large-bf16,large-fp32} rnnt-kl/{large-bf16,large-fp32}
  rnnt-joint/{atomic,production,chunked} rnnt-joint-kl/{atomic,production,chunked}
  subsampling/tf32 depthwise/fp32 packed-depthwise/fp32 rel-pos/{fp32,ragged}
)
nemo_counters() (
  tag="$1"
  export TRITON_CACHE_DIR="$root/cache-$3"
  "$ncu_bin" --target-processes application-only --profile-from-start off \
    --cache-control none --clock-control none --replay-mode kernel \
    --kernel-name-base function --kernel-name 'regex:^(revdiffe)?_[a-z0-9_]*kernel$' \
    --metrics "$metrics" --csv --page raw --log-file "$tag.csv" \
    "$root/env$3/bin/python" "$probe" --suite "$root/$2" "$4" \
    "${cases[@]}" --output "$tag.json"
)
nemo_counters reference control 35 ref
nemo_counters baseline control 35 vtc
nemo_counters compiler control 38 vtc
nemo_counters combined updated 38 vtc
# This reader also uses summarize.py from the same revision.
for file in summarize.py summarize_counters.py; do
  git -C "$root/updated" show 669eb940c12924acfbaa27ede8614bd1a34db10d:benchmarks/nemo/"$file" > "$root/tools/$file"
done
python "$root/tools/summarize_counters.py" --series handwritten reference b1 \
  --series baseline baseline b1 --series compiler compiler c1 --series combined combined u1 > counters.csv
```
