# Mamba validation

All **12 eligible primals** passed the backward-only comparisons
against CPU FP64. The **72 pairs** cover 30 configurations and
include 116 forward outputs and 270 input gradients per checkout.
A second seed checks forward and backward together. These runs,
the expanded fork suite and the timing checks are still in progress.

The [long BF16 SISO composition](TRACKING.md#long-sequence-siso-gradients)
exceeds the angle-gradient threshold on both checkouts. The paired
checks below test the two kernels individually with their actual
interface tensors. See [the discrepancy notes](TRACKING.md#upstream-discrepancies)
for the separate long-sequence and upstream results.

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
These tests are outside the 72 pairs in each phase.
