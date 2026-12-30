# FlagGems kernel performance

## Baseline before FlagGems optimization

[All 2,018 paired times and input hashes](measurements/dev42.csv) cover the
1,009 named cases at their default dtypes on both profiles, with seed 42.
Both checkouts passed the runner's independent checks for every case.
The 692 one-to-one configurations per profile represent 553 distinct
primal definitions. The complete suite exercises 776 differentiated
definitions. Statistics weight each configuration equally.

| Single backward kernel | Dense | Tail |
|---|---:|---:|
| Cases | 692 | 692 |
| Median VTC / handwritten | 1.215× | 1.245× |
| Geometric mean | 1.459× | 1.469× |
| Faster | 185 | 203 |
| Tied | 16 | 13 |
| At most 1.2× handwritten | 341 | 325 |
| Over 2× handwritten | 179 | 163 |
| Sum of VTC medians, µs | 9,993.94 | 7,684.95 |

The sums count one invocation of each configuration. They help rank
potential time savings and do not model a training workload.
The seven Hadamard variants alone account for 4,011.52 µs dense and
3,961.86 µs tail.

| Other kernel scopes | Cases per profile | Dense median VTC / handwritten | Tail median |
|---|---:|---:|---:|
| Multiple launches or other required work | 305 | 0.968× | 0.907× |
| Joint forward and VJP | 10 | 1.428× | 1.535× |
| Joint forward and JVP | 2 | 0.741× | 0.571× |

The multiple-launch row measures the kernels declared as derivatives
on each side. Different algorithms can require different preprocessing,
replay or reduction outside that boundary. Use this row for diagnosis only.
The joint rows include the Triton launches required to produce the value
as well. See [timing scopes](README.md#timing-scopes).

## Caller changes

The [first changes](https://github.com/vimarsh6739/FlagGems/compare/3f9abc365...756f704f8)
restore the original split and join stages and give division reverse
kernels smaller tiles. The previous division schedules spilled on all
six dense cases. The in-place tensor and scalar cases were already faster
than their handwritten counterparts. Both still benefited from shrinking
the tile. Two independent paired runs per case at seed 42 passed on
both profiles. Times below are medians of those two runs in µs.

| Case | Dense before | Dense after | Tail before | Tail after |
|---|---:|---:|---:|---:|
| Hadamard 2D native | 1420.556 | 1.200 | 1405.742 | 1.152 |
| Hadamard 2D FP32 | 1548.268 | 1.377 | 1523.791 | 1.296 |
| In-place general division | 671.847 | 1.776 | 56.801 | 1.328 |
| In-place scalar tensor division | 116.641 | 1.312 | 5.248 | 1.183 |

The [recurrence and reflector changes](https://github.com/vimarsh6739/FlagGems/compare/756f704f8...4e2be36e1)
passed another 112 paired runs under the same protocol. Each tiled
Householder program handles eight independent vectors and retains
the original 128-element reduction. For the special functions, limiting
the number of live recurrences reduced spills or reverse cache traffic.

| Case | Dense before | Dense after | Tail before | Tail after |
|---|---:|---:|---:|---:|
| ORMQR tiled left | 28.417 | 3.024 | 347.780 | 3.520 |
| ORMQR tiled right | 24.544 | 2.992 | 129.344 | 4.016 |
| In-place igamma | 125.345 | 9.136 | 122.593 | 9.023 |
| Special gammainc | 195.682 | 68.896 | 193.634 | 66.752 |
| Psi FP64 | 139.809 | 19.184 | 21.824 | 20.592 |
| Zeta FP64 | 125.857 | 62.977 | 157.153 | 73.120 |

The [next sixteen changes](https://github.com/vimarsh6739/FlagGems/compare/4e2be36e1...fd1a6d8b0)
cover convolution, normalization, interpolation, batched products,
cross-entropy and igammac. The VTC autotuner now owns trial buffers for
the affected searches. The original candidate sets and keys are retained.
On NVIDIA, graph replay makes the cost of a spilling tile visible to the
tuner. All 308 pairs passed in two repeats of 77 cases per profile.
A second seed passed on 117 tail cases across the first three groups,
plus 42 FP16 and 48 BF16 comparisons. These results use the same tolerances.

| Case | Dense before | Dense after | Tail before | Tail after |
|---|---:|---:|---:|---:|
| Batched matrix multiplication | 43.232 | 5.200 | 5.376 | 3.104 |
| FP64 THNN FMA input | 186.658 | 22.336 | 58.624 | 8.256 |
| FP64 THNN FMA joint gradients | 215.042 | 43.216 | 68.928 | 16.752 |
| Static transposed convolution | 170.849 | 79.809 | 166.370 | 77.648 |
| Split weight normalization | 133.762 | 7.599 | 185.890 | 3.728 |
| Large special log-softmax | 14.209 | 4.176 | 10.272 | 3.072 |
| Cross-entropy probability targets | 88.257 | 4.992 | 1.504 | 1.473 |
| Cross-entropy mean | 88.383 | 5.696 | 2.208 | 2.159 |
| im2col | 20.416 | 6.752 | 3.040 | 2.592 |
| col2im | 3.359 | 2.336 | 0.961 | 1.104 |
| TE looping RMSNorm | 54.529 | 43.169 | 43.264 | 23.376 |

The col2im tail changed from a 16 by 32 tile to 16 by 16. Six further
runs of that cached choice had a median of 1.120 µs. The table includes
this regression. All times refer to derivative kernels. Split weight
normalization, for example, has multiple launches and is diagnostic.

Four fresh tuning runs per arm on the same GPU selected different tiles.
Across those runs the col2im tail median was 1.040 µs for both tuners.
The im2col tail median fell from 4.976 to 2.624 µs. The original and
new runs retained the same candidates and keys.

The [fourth group](https://github.com/vimarsh6739/FlagGems/compare/fd1a6d8b0...ac66679aa)
covers 112 cases with two runs per profile. All 448 timed comparisons
passed. Independent tail checks with seed 43 covered all 112 defaults
and 52 alternate FP16 or BF16 combinations. The benchmark used exactly
the same numerical limits for all four groups.

| Case | Dense before | Dense after | Tail before | Tail after |
|---|---:|---:|---:|---:|
| FP64 dilated 2D convolution | 132.512 | 8.016 | 98.593 | 6.208 |
| FP64 staged matrix exponential | 105.345 | 39.009 | 99.201 | 37.601 |
| FP64 im2col joint gradients | 94.849 | 19.440 | 87.841 | 16.000 |
| Linear with weight transpose | 85.664 | 64.833 | 55.808 | 51.553 |
| Causal attention | 48.929 | 26.960 | 35.008 | 12.992 |
| Matrix-vector product | 38.912 | 11.744 | 2.784 | 1.488 |
| Strided renormalization | 33.889 | 3.904 | 24.352 | 2.848 |
| FP64 sparse softmax, dense dimension | 33.120 | 24.800 | 12.640 | 6.240 |
| FP32 sparse softmax, dense dimension | 2.048 | 2.032 | 1.344 | 1.344 |
| Complex standard deviation and mean | 50.720 | 45.584 | 20.192 | 17.921 |

The initial four-warp packed linear tile regressed to 98.417 µs dense.
The selected two-warp pipeline has three stages. The sparse softmax
change partitions independent inner positions only for FP64. A similar
partition for FP32 cost 5.248 µs dense, so the original FP32 schedule
is retained. The normalization and sparse kernels keep their original
reduction widths and saved values.

## Caller changes measured together

[All 2,018 post-change pairs](measurements/caller-dev42.csv) used
[VTC dev42](https://github.com/EnzymeAD/vtc/commit/3e402f6ac9f59481149d6f083aba7dbf9ac9038a)
and [these two FlagGems pins](https://github.com/vimarsh6739/vtc-bench/tree/c17d55a4c0005c62f5005c653b86293b0378225e).
The 57 caller commits changed the GPU instructions for 138 dense and
139 tail cases, counting every timing scope. All inputs, seeds, reference
revisions, compilation environments and timing scopes match the baseline.
The table below includes every single-kernel pair, including the ones
with unchanged code. Speedup divides baseline VTC time by the new VTC
time in each pair. A value above one means the generated kernel improved.

| Single backward kernel | Dense | Tail |
|---|---:|---:|
| Geometric mean VTC speedup | 1.2255× | 1.2200× |
| Median VTC speedup | 1.000× | 1.000× |
| At least 10% less VTC time | 83 | 78 |
| Over 10% more VTC time | 0 | 1 |
| Sum of VTC medians, µs | 3,127.40 | 1,834.57 |
| Median VTC / handwritten | 1.162× | 1.204× |
| Geometric mean VTC / handwritten | 1.192× | 1.205× |
| Faster / tied / over 2× handwritten | 205 / 21 / 139 | 219 / 16 / 130 |

The one slowdown over 10% was the col2im tail (0.961 to 1.120 µs).
The dense embedding renormalization case with duplicate flags again
had inconsistent launch sequences after several hundred measurements.
Both arms passed from fresh workers. A smaller replay experiment found
that Kineto called the third setup event in the CUDA graph
`Memset (Unknown)` on one replay and `Memset (Device)` on the next.
The generated Triton kernel was the 25th event. The runner now isolates
this case in its own process on each side. It still requires three
complete traces with every event in the same order.

## Caller choices after the compiler pilot

[These caller changes](https://github.com/vimarsh6739/FlagGems/compare/ac66679aa99f3ddf105d1973cffccdcd1b010a47...fd041104a36a0cb575c9d3ced3d71d3e9c1675ab)
were timed on the same RTX 5090s. The two numbers
in each cell are dense and tail microseconds. Each trial ran the same
input through both checked workers. These trials compare one change at a
time. The full-suite speedups come from the full sweeps.

| Generated computation | Before | After | Change |
|---|---:|---:|---|
| Packed Cartesian product | 6.74 / 6.50 | 4.42 / 3.04 | One warp of 32 rows per packed pullback |
| cuDNN large batch norm, sum of three derivatives | 12.80 / 20.27 | 11.54 / 13.66 | 256 elements per reverse apply, original statistics grid |
| Incomplete gamma | 69.19 / 67.36 | 22.46 / 26.78 | Evaluate the diagonal transpose product with one VTC forward-mode launch |
| Static transposed convolution, sum of four derivatives | 79.46 / 77.76 | 45.22 / 44.99 | Native FP16 inputs with FP32 gradients and 32 input channels per reverse tile |

The first two comparisons use the compiler's new local gradient reductions
on both sides. The gamma baseline comes from the full dev42 caller sweep.
Gamma keeps the shape passive. The derivative with respect to the second
operand is diagonal, so its JVP with the actual output cotangent computes
the requested VJP. The runner keeps this in the backward category, charges
the entire kernel including its primal store, and records
`diagonal_jvp=true`. The two joint GLU JVPs still have their own category.

For gamma, the rank-one primal has a compile-time choice for the Lentz
continued fraction. The ordinary forward still evaluates `C * (1 / D)`.
The FP32 derivative uses `1 + (C - D) * (1 / D)` in the same recurrence.
Once C and D agree, the update is exactly one. This avoids accumulating
reciprocal rounding errors for the rest of the 299 iterations. Both VTC modes
retain strong-zero handling in AD. There is no additional backward kernel.
The original reverse path remains in use for other input precision
combinations.

Two one-element inputs failed the FP32 relative norm limit with both the
old reverse and a direct JVP of the original expression. The largest
errors were 4.65e-6 and 5.13e-6 respectively. The centered expression
passed 64 size and seed combinations with a worst relative error of
6.01e-7. The two failing seeds are now upstream regression tests.
The main timing cases passed twice per profile for seeds 42, 43 and 45.

The extra Cartesian product test covers a partial warp with some passive
operands. Its cancellation probe passed 64 repetitions. The two cuDNN
test modules passed 229 cases with nine skips on both dev42 and the
compiler candidate. The added layouts cover FP64 training and a spatial
dimension of 291 in evaluation.

The static NVIDIA transpose2d path had widened four tensors before the
reverse launch. Loading FP16 and BF16 operands directly also enables the
low-precision dot instructions inside each derivative. Each residue still
accumulates into the same FP32 buffers. The timings exclude all casts
on both sides. Each profile passed two checked runs per dtype. The 32
upstream quick tests include a partial channel tile, noncontiguous
layouts and subsets of the requested gradients.

## Follow-up checks with the compiler candidate

[Four more changes](https://github.com/vimarsh6739/FlagGems/compare/fd041104a36a0cb575c9d3ced3d71d3e9c1675ab...4196c10f77a256a57c0168ee28b9e84d85d04425)
use the [same compiler](https://github.com/EnzymeAD/Enzyme-JAX/commit/cecd0f996eb8aea38ee64d17439d3454e4ce423e)
for the original and updated launches. Each pair of times gives dense
and tail kernel microseconds on the two RTX 5090s. The updated versions
ran twice, including the reference and FP64 checks. These comparisons
are separate from the complete runs.

| Case | Before | After | VTC caller change |
|---|---:|---:|---|
| Batched sum of matrix products | 45.18 / 8.19 | 15.68 / 2.88 | Add two 16 by 16 reverse tiles to the original search |
| Sparse row sum, FP32 | 12.26 / 3.04 | 1.18 / 0.93 | Spread columns over blocks of eight |
| Sparse row sum, FP64 | 23.87 / 4.61 | 1.34 / 0.93 | Spread columns over blocks of four |
| Permutation | 25.86 / 17.89 | 8.22 / 1.60 | Bound the loop by the rank and use one warp |
| Chunked log-softmax | 16.45 / 7.74 | 6.02 / 4.93 | Detach the running peak and independently tune reverse column tiles |

In `addbmm`, the two generated reverse dots required 255 registers per
thread with 48 spills in the dense case and ten spills on the tail.
The selected tiles had no spills. A second seed passed both profiles.
The wider upstream test includes three ragged dimensions and a second
32-wide contraction tile. All 23 upstream quick tests passed, as did
the 15 backward tests on dev42. The row-sum suite passed 58 with 51
skips, including FP32 and FP64 strided cotangents. The layout and
permute-copy suites passed 29 tests.

### Cancellation at the online log-softmax maximum

The added shape `(2, 4099, 3)` along axis 1 exposed a peak gradient
error of 1.91e-5, exceeding the upstream 1e-5 absolute and relative
limits. The running maximum rescales both terms of the online normalizer.
Its contribution cancels when computing the final log probabilities.
The generated reverse had accumulated the rounding error from these
paths at the maximum. Marking just this rescaling value with
`vtc.stop_gradient` preserves the forward arithmetic. VTC computes the
entire derivative. It saves half as much internal history per program
on the dense benchmark, 32,768 bytes instead of 65,536.

With independent FP64 autograd, the original expression failed 7, 11,
15 and 21 of 48 checks at widths 256, 512, 1024 and 4096 respectively.
The revised expression passed all 192 checks. The inputs used CUDA seeds
0 through 47, with two tied entries set to 4 whenever the seed modulo
five was one. Both compiler versions passed all twelve upstream quick
tests, including the added shape and fixed seeds 3 and 20.

```sh
python run-benchmark.py flaggems --op addbmm sparse_sum_rows sparse_sum_rows_double experimental_permute special_log_softmax_chunked --config tail --kernel-only
(cd flaggems-vtc && PYTHONPATH=src python -m pytest -q --quick tests/test_{addbmm,_sparse_sum_backward,vtc_experimental_layout,permute_copy,special_log_softmax}.py)
```

## Full compiler pilot and follow-up checks

All 2,018 pairs passed with the [first compiler candidate](https://github.com/EnzymeAD/Enzyme-JAX/commit/cecd0f996eb8aea38ee64d17439d3454e4ce423e)
and [the first 65 caller changes](https://github.com/vimarsh6739/FlagGems/commit/4196c10f77a256a57c0168ee28b9e84d85d04425).
For 1,384 single-kernel cases, geometric mean speedup over the original
VTC baseline was 1.2880×. Over the first caller sweep it was 1.0533×.
Both ratios include additional caller changes since the first sweep.
Median speedup was 1.00×. Time fell by at least 10% on 236 cases and
rose by more than 10% on four. The first four rows below revisit those
regressions.

The following spot checks compare that pilot to the [next compiler
candidate](https://github.com/EnzymeAD/Enzyme-JAX/commit/727b3cd48db924b27b8b484d91b6bf3c663c94cf)
with [further caller changes](https://github.com/vimarsh6739/FlagGems/compare/4196c10f77a256a57c0168ee28b9e84d85d04425...d3e4b21ba4889f3125de08be6dcb2f976f0f7f56).
Each measurement is the median kernel time in microseconds for one
profile. Both arms ran twice per profile. These numbers use the first
run, with the second as a repeat. Setup, compilation, autotuning and
input copies are outside the measured kernel interval.

| VTC backward | Profile | Pilot | Follow-up | Change |
|---|---|---:|---:|---|
| Transposed 2D FMA weights, FP64 | Dense | 21.152 | 6.816 | Keep short independent FP64 updates and use one warp |
| Multi-axis nansum | Tail | 1.920 | 0.737 | One reverse tile per compressed row |
| Exact nearest 2D | Tail | 2.688 | 1.152 | Independent planes |
| Experimental in-place ReLU | Dense | 1.216 | 0.960 | Smaller reverse tiles |
| Bicubic | Tail | 25.793 | 3.456 | Add narrow pixel tiles to reverse tuning |
| cuDNN batch norm loop | Tail | 19.840 | 6.368 | Process a medium channel in one 16-warp block |
| Packed FlashAttention | Dense | 12.193 | 5.856 | Reduce the number of key tiles in a short head |
| Split FlashAttention stage | Dense | 11.648 | 4.992 | Preserve partition boundaries at native key width |
| Ordered sparse log-softmax | Dense | 61.281 | 38.400 | Replay the centered input and unroll four iterations |
| Matrix multiplication | Dense | 11.488 | 2.528 | Expose more independent small dot pairs |
| Matrix-vector add | Dense | 13.696 | 2.208 | Eight rows per program and wider vector tiles |
| Average pool3d | Dense | 14.080 | 5.024 | Native VTC autotuning and smaller stencils |
| Antialiased bicubic | Tail | 14.272 | 5.312 | Separate planes and small interpolation tiles |
| Experimental im2col | Tail | 9.184 | 1.088 | One warp with fewer concurrent scatter addresses |
| Sparse sum over dense dimensions | Dense | 9.536 | 2.719 | Eliminate the primal accumulator and distribute panels |
| Strided cumsum | Dense | 11.072 | 7.744 | Coalesce both shadows using the seed as the unused linearization point |
| Last-axis in-place renorm | Dense | 7.488 | 2.656 | Omit the scaled result and replay immutable reads |

The matrix tiles keep FP32 dot accuracy. Dense, packed and split
attention retain all original masks and segment bounds. Small FP64
convolutions use more programs for weight reduction. The two margin loss
pullbacks use the validated target prefix length to bound replay.
The short-axis moment kernels expose an eight-column tile to the compiler.
The compiler packs independent columns into a single widened reduction only
when the original sum and squared-deviation sweeps match.

Both renorm kernels still update the input in ordinary forward calls. An
optional destination allows the generated pullback to omit the scaled
result. Its two reads of the original point are immutable. This removes
the dense last-axis history, which previously used 8 KiB per program.
The tail last-axis case still uses 768 bytes for the remainder.

The sparse sum, sparse softmax group sum, reduced binary cross-entropy
and FP32 vdot pullbacks only need the destination cotangents. Their
specialized atomic additions discard every old value and supply no
synchronization to other operations. Only the reverse specialization
uses relaxed ordering, with `DuplicatedNoNeed.from_seed`. Ordinary
forward calls retain the original acquire-release ordering.

A second long-row log-softmax check exposed two problems around the
4096-column boundary. The stabilizing shift accumulated cancellation
at the row maximum. Two separate accesses to the same low-precision
input could also round the partial gradients before adding them.
Detaching the shift and using a single FP32 shadow until the final cast
passed 288 checks spanning 16 seeds, six widths and three dtypes.
This retains the native input, the original forward and the existing
error limits.

## Reproduce

* [VTC dev42](https://github.com/EnzymeAD/vtc/commit/3e402f6ac9f59481149d6f083aba7dbf9ac9038a)
  with enzyme-ad `0.0.10+vtc.7a299890a.716ea82b7`.
* [Reference](https://github.com/flagos-ai/FlagGems/commit/eac28f87909f6412523c8d78fed3888f9e035b56)
  and [original VTC implementation](https://github.com/vimarsh6739/FlagGems/commit/3f9abc3650e4363332aa5e4d868cf49fd1ef9e11).
* CPython 3.13.13, PyTorch `2.12.0a0+git0d62256`, Triton
  `3.9.0+git5155a9a3`, CUDA 12.9, driver 575.57.08. Each profile used
  one RTX 5090 for both arms. Clock frequencies were not locked.
  The two separate processes took turns on the same device. The original
  tuning policies were enabled. Three trials of 31 warmed replays each
  contribute the central 17 replays to the trial medians. Ratios use
  the median of three trials. Setup and compilation are excluded.
* The first run used [13f9a89](https://github.com/vimarsh6739/vtc-bench/commit/13f9a898f534f10047cbaae2d9e3411a14f40f6e).
  An inconsistent dense `embedding_renorm_flags` capture was rejected and
  both arms were rerun in fresh processes. The original multi-axis
  logsumexp backward copies sizes and strides from host memory. Reruns
  used the eager mode on both arms after [d6f7474](https://github.com/vimarsh6739/vtc-bench/commit/d6f747452730a59d9155c98cca32bf821118803a).
  All three reruns use the same kernel selection, seeds and tolerances.
  The commands below include those runner changes.

```sh
git checkout --detach edd67ea867195b05ce56aea3fe05ee77ef57d1e4
git submodule update --init -- flaggems-ref flaggems-vtc
python -m pip install -r benchmarks/flaggems/requirements.txt
export TRITON_CACHE_AUTOTUNING=1
for profile in dense tail; do
    export TRITON_CACHE_DIR="$PWD/results/cache/$profile/triton"
    export FLAGGEMS_CACHE_DIR="$PWD/results/cache/$profile/flags"
    python run-benchmark.py flaggems --op all --config "$profile" \
        --seed 42 --replays 31 --kernel-only --output "results/$profile.json"
done
```
