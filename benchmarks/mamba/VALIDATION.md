# Mamba validation

This page records the initial integration, including operators that use
inline assembly. For the pure Triton subset on the optimized fork, see
[kernel timings and validation](performance.md).

All **12 eligible training primals** passed independent FP64 checks.
We tested 30 configurations across **72 backward-only pairs** with
seed 42 and **46 forward-plus-backward pairs** with seed 43. In total
each checkout passed 594 individual output and gradient comparisons.
The backward matrix alone checked 116 forward outputs and 270 input
gradients. The paired results count each configuration and dtype once
per phase.

**Long BF16 SISO composition still fails the angle-gradient limit
on both trees.** The isolated VJPs pass with the actual boundary
tensors. The split batch also exceeds the initial-angle gradient
limit on the fork. See [the investigation](TRACKING.md#long-sequence-siso-gradients)
for the measured errors and separate commands.

The [tested runner](https://github.com/vimarsh6739/vtc-bench/commit/8b9e06e088af669cdc206696d65b8feeb6b44ee8) pairs
[the frozen upstream tree](https://github.com/state-spaces/mamba/tree/e9594ce1c732d97440f0332fdc43170a2294dbfa) with
[the generated implementation](https://github.com/vimarsh6739/mamba/tree/af1d0ce20b4504a40935eb6bfd64ec3117af6074).
Both submodules and the benchmarking repository were clean. The runs
used seed 42, normal upstream autotuning and the [documented environment](README.md#setup).
The workers verified the input fingerprints, dtype and stride metadata,
toolchain hashes, output shapes and the exact launch sequences before
pairing results. Each case passed a repeated pullback and a zero-seed check.

## Error by precision

All values are maxima over individual outputs and input gradients with
CPU FP64 PyTorch autograd as the reference. The tensor count refers to
one checkout. The two columns for each arm give relative L2 and the max
absolute error divided by the max absolute reference value.

| Precision | Pairs | Tensors | Upstream L2 | Upstream peak | VTC L2 | VTC peak |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP32 | 25 | 112 | 6.355e-06 | 1.015e-05 | 6.422e-07 | 1.155e-06 |
| FP16 | 21 | 96 | 0.0006135 | 0.0006173 | 0.0003738 | 0.0005024 |
| BF16 | 26 | 178 | 0.006666 | 0.007768 | 0.005172 | 0.006856 |

## Error by configuration

Each cell gives the worst relative L2 across the tensors in the case,
in upstream / VTC order. A dash indicates a precision unavailable in
the paired interface. The launch count is for the upstream reverse.
Each generated arm used exactly one reverse Triton launch.

| Case | Launches | FP32 | FP16 | BF16 |
| --- | ---: | ---: | ---: | ---: |
| `swiglu/default` | 1 | 5.79e-08 / 6.17e-08 | 0.000207 / 0.000207 | 0.00166 / 0.00166 |
| `swiglu/tail` | 1 | 5.83e-08 / 6.09e-08 | 0.000209 / 0.000209 | 0.00168 / 0.00168 |
| `gated-norm/default` | 1 | 1e-07 / 2.77e-07 | 0.000209 / 0.000209 | 0.00167 / 0.00167 |
| `gated-norm/pre-gate` | 1 | 1.11e-07 / 2.58e-07 | 0.000208 / 0.000208 | 0.00166 / 0.00166 |
| `gated-norm/no-gate` | 1 | 1.08e-07 / 2.67e-07 | 0.000207 / 0.000207 | 0.00167 / 0.00167 |
| `layer-norm/default` | 1 | 1.06e-07 / 2.13e-07 | 0.000208 / 0.000208 | 0.00167 / 0.00167 |
| `layer-norm/parallel` | 1 | 1.03e-07 / 2.22e-07 | 0.000215 / 0.000214 | 0.00172 / 0.00171 |
| `layer-norm/rms` | 1 | 1.03e-07 / 2.21e-07 | 0.000205 / 0.000205 | 0.00169 / 0.00169 |
| `bmm/default` | 1 | 1.34e-07 / 1.34e-07 | 0.000208 / 0.000208 | 0.00167 / 0.00167 |
| `bmm/both` | 2 | 1.35e-07 / 1.34e-07 | 0.000209 / 0.000209 | 0.00167 / 0.00167 |
| `state-passing/default` | 1 | 9.91e-08 / 1.07e-07 | 0.000208 / 0.000208 | 0.00168 / 0.00168 |
| `state-passing/no-init` | 1 | 1.28e-07 / 1.36e-07 | 0.000207 / 0.000207 | 0.00169 / 0.00166 |
| `chunk-cumsum/default` | 1 | 1.46e-07 / 9.67e-08 | 0.000213 / 0.000213 | 0.00166 / 0.00166 |
| `chunk-cumsum/no-bias` | 1 | 1.59e-07 / 1.3e-07 | 0.000185 / 0.000185 | 0.00173 / 0.00173 |
| `chunk-state/default` | 2 | 1.41e-07 / 1.67e-07 | 0.000294 / 0.00036 | 0.0024 / 0.00289 |
| `chunk-state/tail` | 2 | 1.38e-07 / 1.62e-07 | 0.000305 / 0.000374 | 0.00237 / 0.00289 |
| `chunk-scan/default` | 5 | 2e-07 / 1.99e-07 | 0.000613 / 0.000223 | 0.00445 / 0.00175 |
| `chunk-scan/plain` | 5 | 1.99e-07 / 1.44e-07 | 0.000294 / 0.000294 | 0.00233 / 0.00242 |
| `angle-dt/default` | 1 | 6.33e-06 / 6.42e-07 | 0.000212 / 0.000212 | 0.00168 / 0.00168 |
| `angle-dt/plain` | 1 | 6.36e-06 / 4.15e-07 | 0.00021 / 0.00021 | 0.00166 / 0.00166 |
| `angle-dt/packed` | 1 | 6.18e-06 / 3.32e-07 | 0.000219 / 0.000219 | 0.00174 / 0.00174 |
| `segsum/default` | 2 | 1.13e-07 / 1.17e-07 | — | — |
| `segsum/c16` | 2 | 8.96e-08 / 9.51e-08 | — | — |
| `segsum-varlen/default` | 2 | 8.3e-08 / 8.71e-08 | — | — |
| `segsum-varlen/aligned` | 2 | 7.07e-08 / 9.1e-08 | — | — |
| `siso/default` | 5 | — | — | 0.00667 / 0.00374 |
| `siso/plain` | 3 | — | — | 0.00384 / 0.00397 |
| `siso/packed` | 5 | — | — | 0.00667 / 0.00406 |
| `siso/wide` | 5 | — | — | 0.00366 / 0.0036 |
| `siso/long` | 5 | — | — | 0.00439 / 0.00517 |

## Forward and backward in one call

At the same pins, **46 additional pairs** passed the training phase with
seed 43. The input hashes differed from seed 42. The runner observed a
fresh forward and the expected reverse launches, verified zero seeds,
checked input and saved tensor integrity, and checked two replays.
These cases cover 208 outputs and gradients per checkout. BF16 was
checked in the primary backward suite, including its forward results.
We omitted the second-seed BF16 training run.

| Precision | Pairs | Upstream L2 | Upstream peak | VTC L2 | VTC peak |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP32 | 25 | 6.225e-06 | 1.236e-05 | 5.884e-07 | 9.015e-07 |
| FP16 | 21 | 0.0006689 | 0.001264 | 0.0003664 | 0.0005013 |

## Double input storage

[Separate compatibility checks](README.md#double-input-storage)
passed for all 12 generated operators. We checked 75 VTC tensors and
72 upstream tensors against CPU FP64. Eleven configurations ran on
both sides with identical input and cotangent hashes and identical
result dtypes. In the mixed BMM case, the frozen backward exceeded
the hardware shared memory limit. The generated result and both
gradients passed independently.

The [precision controls](TRACKING.md#double-input-storage) include
four wider configurations that fail in both forward implementations.
The separate gated norm diagnostic also reports a strict FP64
replay comparison failure on both checkouts. All eight norm cases
on each checkout passed the independent equations at FP32 bounds.
These tests are separate from the paired matrix.

## Additional correctness tests

The [setup and commands](README.md#additional-tests) include optional
dependencies. The reference column refers to the original checkout.
Several tests are diagnostics with disabled assertions or known
failures. Their exit codes alone do not establish numerical accuracy.

| Test or check | Reference | VTC |
| --- | --- | --- |
| Fork-specific FP64 and regression tests | — | 74 passed together, 27 additional cases passed in focused tests |
| [Wrapper launch checks](compositions.py) | — | 25 cases with expected launch names |
| Gated normalization | 40 passed, 24 skipped | 40 passed, 24 skipped |
| SSD | 23 passed, 1 failed | 23 passed, 1 failed |
| [Causal BMM](TRACKING.md#causal-chunk-bmm), lower triangle | Both factor gradients passed | Both factor gradients passed |
| Determinism, including three Mamba2 model tests | 35 passed | 35 passed |
| Generation | 3 passed | 3 passed |
| SISO training and pruning | 6 completed | 6 completed |
| Blackwell SISO regression | Original test failed, full-batch check passed | Same |
| SISO one-token step and step versus forward reference | Step passed, reference diagnostic completed | Same |
| 2,345-token angle wrap | One raw output mismatch in each dtype, all gradients passed | Same |
| Long SISO gradient checks on head zero | Both compositions failed, isolated checks passed | Same |
| Packed versus dense Mamba-3 modules | 2 SISO and 2 MIMO passed | 2 SISO and 2 MIMO passed |
| [Dense partial tail](TRACKING.md#dense-segment-sums-at-a-partial-chunk) | 145 padded entries changed | No entries changed |
| Embedded segment-sum checks | 4 passed | 4 passed |
| [Public MIMO caller](TRACKING.md#fp64-check-of-the-public-mimo-caller) against FP64 | Dense and packed passed | Dense and packed passed |
| TileLang public N16 schedule | Warp layout error | Same |
| N16 MIMO backward, including outputs before rank reduction | 4 passed | 4 passed |
| Large TileLang MIMO smoke cases | 2 failed | 2 failed |
| Split SSD with a separate SwiGLU branch | 1 passed, 3 failed | 4 passed |
| Selective state update during decoding | 539 passed, 1 failed | 539 passed, 1 failed |
| Embedded rotary and two trapezoid helpers | All passed | All passed |

The full 74-test run and 25 wrapper traces used the
[initial complete fork](https://github.com/vimarsh6739/mamba/commit/69552f7d3d6fbf4e0d736ba60e2c6b6209be5950).
The traces covered seven scans, six SSD compositions, four split
branches and eight SISO tests. The 27 added tests cover double input
storage. Each passed in its operator's focused suite. These counts
overlap with the public API and model tests. The upstream and
standalone rows record results during integration. The five paired
reports above all use the final submodule pins.

The gated-norm skips come from upstream guard clauses for an
absent gate or an unavailable pre-gate LayerNorm reference. SISO
training includes two numerical
diagnostics with disabled assertions and four pruning cases.
The two standard N16 TileLang comparisons exercise the Triton
segment kernels with all 14 upstream FP32 gradient checks. Two
more use unprojected outputs with 11 active gradient checks.
The large smoke cases exceed the device's shared-memory limit
before the Triton VJPs.

[The discrepancy log](TRACKING.md#upstream-discrepancies) explains
the original SSD, decode, SISO and SwiGLU issues and gives independent
checks. The unchanged inference kernels have no paired backward.
The three Mamba2 determinism tests run through the generated public
path. Several lower-level tests exercise the upstream private helpers
retained in the fork. The wrapper launch checks independently guard
against re-entering those helpers in training.

## Compiler controls

The [compiler notes](TRACKING.md#compiler-observations) include
standalone reproducers. Eight intentionally failing invocations
reproduced the documented compiler diagnostics. Twelve passing
controls checked the corresponding workarounds against FP64. The
large isolated gated scan also reproduced the assembler timeout.
The high-memory promoted tile assembled but exceeded shared-memory
limits. Both FP16 and BF16 full operators ran with the original
autotune search intact.

## Timing scope

A [SwiGLU smoke test](README.md#timing) during development exercised
both timing scopes and produced finite ratios. The focus here is
functional correctness. We made no performance comparison across
the suite and did not run a performance sweep.
