# Generative Recommenders kernel tracker

Pinned [upstream source](https://github.com/meta-recsys/generative-recommenders/tree/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops). IDs refer to definitions at that revision. Paths below start at `generative_recommenders/ops/`.

All 1,083 tracked entries were searched. The Python AST contains 89 `@triton.jit` definitions, including 28 inline helpers and 61 entry points. Of the latter, 36 have a training derivative or a related comparison, 21 are backward-only, and 4 have no derivative to replace. No handwritten Triton JVP was found. AOT specs importing kernels, tuning candidates, dtypes and flags do not count as extra definitions. External CUTLASS and CK submodules are separate C++ dependencies.

A split may itself serve as the derivative of a concat and vice versa. Each is counted once as a primal. A plus sign in the reference column denotes more work in the backward, including reductions. An identity can be a returned alias. Multi-launch comparisons must stay separate from single-kernel numbers.

## Coverage at a glance

| Category | Definitions | Interpretation |
|---|---:|---|
| Single Triton backward | 20 | 19 existing training comparisons plus the unused persistent attention grid (23) |
| Multi-launch backward | 13 | One primal compared with all its reference gradient work |
| Full-precision training surrogate | 1 | FP8 GEMM (12), with separate output and gradient oracles |
| Missing TLX support | 2 | TMA warp-specialized GEMMs (5, 6) |
| Additional forward-only AD checks | 2 | Row quantization scale (9) and ordinary SwiGLU (88), with no timing denominator |
| Other forward-only entries | 2 | Random mask generation (28) and TLX SwiGLU (87) |
| Backward-only kernels | 21 | Handwritten derivative work |
| Inline helpers | 28 | Inlined into callers |

Among the 61 entry points, 39 have a continuous output or a training
gradient contract. The remaining 22 are 21 derivative definitions and the
integer random mask generator. All 36 targets that run on the validation
host have AD checks. The other three require TLX, including one
forward-only SwiGLU with no handwritten backward.

The 36 comparison candidates comprise 35 mathematical pullbacks and one
training surrogate. Of the 35, 33 ran against FP64, including the direct
launch of the dormant grid. IDs 5 and 6 need the unavailable TLX stack.
IDs 9 and 88 add VTC validations outside this denominator. No timing
is assigned to a missing derivative. Each linked commit below belongs to
the [fork branch](https://github.com/vimarsh6739/generative-recommenders/tree/vtc).
See the [runner guide](README.md) for the validation protocol.

The 61 entry points include two definitions with no host launch at
the pin, 23 and 81. ID 67 is launched through `torch.library.wrap_triton`. The
helper table lists direct callers in the upstream JIT source. IDs
8 and 40 are integrations with CuTeDSL RO-norm and CUDA preprocessing
respectively. Neither has a standalone Triton primal. In the Triton
preprocessing wrapper, the pointwise SiLU is an ATen operation. The
separate LayerNorm, addmm and attention launches have their own entries.
The fused backward kernels that also reconstruct a forward activation
are identified under [gating and dropout](#fused-normalization-gating-and-dropout).

## Correctness results

Both submodules are pinned. There are 34 paired definitions and two
additional correctness-only definitions. The ordinary and persistent
attention grids have separate registry entries and separate fork commits.

### Split kernel scheduling

The [eight split changes](https://github.com/vimarsh6739/generative-recommenders/compare/afcf7cf...efa178f2eef1c79ea1c519f87f8e6425ebf5b4ee) retain each
Triton entry point and differentiate its forward definition. Each pair
runs one reverse launch per side. The caller still honors
`zeroed_grad_args` on every replay. No compiler, timer, reference pin or
saved tensor changes were needed.

The [matched dev38 results](split-performance.md) cover 21 configurations
in three precisions. Each split and input gradient matched FP64 exactly
with seeds 42 and 137, including replays. All 63 generated reverses improved.
The geometric mean of VTC time divided by handwritten time fell from
1.656× to 0.904× for backward and from 1.360× to 0.717× for the combined
step. Seven reverses trailed by over 1%, all dense-left cases. The
largest gap was 0.064 µs.

On the earlier `afcf7cf` pin all 63 split comparisons issued atomic adds.
At width 67 the 40 FP16 and BF16 kernels used 32-bit compare-and-swap
loops. The [store diagnostic](repros/split_ownership.py) holds the input
tiling constant and toggles the full-storage precondition for a direct
store on dev38. It checks the gradient against FP64 autograd and times
only the generated kernel.

The new schedule assigns contiguous input rows to each program. For a
packed row `i`, let `a[z+1]` be the end of the left segment in batch `z`,
`b[z]` the start of the right segment, and `p` the right prefix length.
The left segment ends at packed position `a[z+1] + b[z] + p`. The kernel
counts left rows at the midpoint of row `i` using doubled integers.

```text
tag = max(0, max_z min(2 * (i - b[z] - p) + 1, 2 * a[z+1]))
left_row = tag >> 1
right_row = i - left_row
use_left = (tag & 1) != 0
```

Within a left segment the count increases by one per row. In the gaps
the previous segment caps the count. Earlier caps are smaller and later
segments subtract more right rows. Only the left segments have an odd
tag. This handles repeated offsets and prefix-only sequences without
building a row map. The scan uses at most 128 offset pairs and requires
fewer than 2³⁰ input rows so the doubled count fits int32. Element
addressing uses 64-bit row products.

The legacy and tensor APIs keep the sequence grid above those limits
and on short FP32 grids (at most eight positions per sequence or 256
padded rows). Helion retains its flattened sequence grid for uncovered
trailing rows or a scan outside the bounds. The load-balanced kernel
uses its tile search on long segments and can search larger batches
without the scan. Large batches with widths divisible by 16 keep its
original side-specific grid. Every schedule still uses VTC in reverse.

The 22 fork split tests, 15 upstream split checks and the upstream
concat/split tracing test passed. The fork tests include the scan cutoff,
empty sides, partial tiles, a feature-loop boundary, strided offsets
and overlapping or negated cotangents.

### Kernel timing

[Both timing modes](README.md#measurement) run the original caller and
exclude its gradient initialization, copies and conversions from the
kernel ratio. The caller honors `zeroed_grad_args` on every launch.
The first exclusive write can overwrite a gradient. Atomic reductions
and skipped elements can still depend on its initial value.
Multi-launch comparisons include every derivative launch, including
both occurrences of the embedding backward. The [earlier graph
results](performance.md#full-backward) include caller setup.

The [kernel timer](https://github.com/vimarsh6739/vtc-bench/commit/fab33233b5c114bd5e556066fa8cc431922d880b)
passed all 25 CPU tests and all 128 FP32 checks on the dev38 stack.
Both timing modes passed all 121 paired configurations with seven
measured replays per trial. The backward run has 53 one-to-one pairs,
53 cases with two handwritten launches and 15 ATen references.
The [weighted LayerNorm comparison](performance.md#weighted-layernorm-without-caller-setup)
uses 17 measured replays per trial in all three dtypes.

### Optimized callers on dev38

This earlier study used `afcf7cf`. The [split comparison](split-performance.md)
above covers the subsequent changes to all eight split definitions.

The [full FP32 replay check](VALIDATION-dev38.md) passed all 128 cases
with seed 42. This covers 305 handwritten and 317 generated gradient
tensors. All 121 paired configurations replayed their backward and
forward-plus-backward three times on each side. The largest generated
gradient relative L2 error against FP64 was 4.38e-7.

The changes affect 41, 50, 51, 56, 57, 58 and 75. Each still runs
one VTC-generated reverse kernel. Handwritten BMM and affine LayerNorm
each use two launches. Among those seven operators, the five splits allow direct comparisons
of one backward kernel per side. See the [matched dev38 results and commands](performance.md)
for the before and after times, hardware counters and remaining gaps.

Both arms passed all 23 affected configurations at each precision
with seeds 42 and 137. There are 42 requested gradients per seed and
precision. The table reports the worst generated errors over both
seeds. All split outputs and gradients matched exactly.

| Input | Passing pairs | Generated gradients | Largest relative L2 | Largest relative infinity norm |
|---|---:|---:|---:|---:|
| FP32 | 46/46 | 84/84 | 4.51e-7 | 7.82e-7 |
| BF16 | 46/46 | 84/84 | 0.00201 | 0.00290 |
| FP16 | 46/46 | 84/84 | 0.000222 | 0.000428 |

All 71 fork regressions and 21 CPU protocol tests passed. The targeted
upstream checks passed 15 split cases, three fake-tracing cases, three
LayerNorm cases and two jagged BMM cases. The two storage methods
are included in those counts. The unchanged upstream BMM method ran
against the fork with managed memory. The extra full-grid BMM oracle
compared 2,153,430 rows against per-sequence FP64 autograd. The largest
gradient relative L2 errors were 3.61e-7 in FP32 and 0.00167 in BF16.

### Original integration on dev33

The following totals and upstream test table describe the
[original integration](VALIDATION.md). The full BF16 and FP16
suites were outside the targeted dev38 rerun. Their historical
failures remain recorded below.

The 128 configurations comprise 51 single-backward cases, two more
on the dormant grid, 64 multi-launch cases, four surrogate cases and
seven supplementary checks. The reference has 305 requested input
gradient tensors. The supplementary checks add 12 on the VTC side.
With seed 42 all 317 VTC gradients passed at all three precisions.
The 121 paired cases also check three replays per backward and step
in each checkout. All 128 FP32 cases passed again with seed 137.
The [per-definition FP32 report](VALIDATION.md) records the largest
errors and global scratch allocations. All 65 fork regression tests
passed. The largest warmed VTC gradient relative L2 errors with seed
42 were 4.81e-7 in FP32, 0.00244 in BF16 and 0.000304 in FP16.

| Input dtype | Reference pass | VTC pass | VTC gradients passing | What failed |
|---|---:|---:|---:|---|
| FP32 | 128/128 | 128/128 | 317/317 | None |
| BF16 | 120/128 | 124/128 | 317/317 | Four reference table reductions and four passive code checks on each side |
| FP16 | 121/128 | 125/128 | 317/317 | Four reference table reductions and three passive code checks on each side |

These are strict pass counts. Each [table reduction](#position-embeddings)
case misses both FP32 table gradients in the reference. The other
differences concern [E4M3FN bytes](#fp8-side-outputs-and-training-precision)
after FP32 scaling. The lower-precision commands each return status 1.
Every numerical failure retains the input layout, launch metadata,
stage and error in the JSON. No failed configuration is timed.

Both [timing smoke commands](README.md#measurement) ran on the same clean
revisions. The backward run exercised a single-kernel pair, a reduction
with additional launches and a full attention backward. The step run
covered CUDA graphs and the eager Helion split. The recorded ratios
matched direct division of the two independently recorded medians.
Use a dedicated GPU and more trials for performance evaluation.

```sh
python run-benchmark.py generative-recommenders --op all --config all --seed 137 --check-only
for dtype in float32 bfloat16 float16; do
  python run-benchmark.py generative-recommenders --op all --config all --check-replays \
    --dtype "$dtype" --output "results/generative-recommenders/check-$dtype.json"
done
```

### Upstream checks

All commands and environment details are in the [runner guide](README.md#upstream-tests).
Across the reported upstream groups, 92 distinct test cases passed,
five skipped for explicit dependencies or hardware and one failed.
Repeated runs of the same test count once. The 65 fork regressions are
separate. Counts below are collected test cases unless a row names
individual examples. For position and jagged BMM we also reran the
unchanged large test files from the reference against the fork. Both
passed with [managed memory](README.md#storage-tests-above-device-capacity).

| Group | Outcome on dev33 |
|---|---|
| Fork AD regressions | 65 passed |
| LayerNorm, RMS, mm, FP8, signatures and HSTU bias | 29 passed. Three need internal Hammer tools, one needs SM100 and one needs A100 with TLX. Two further large-tensor methods passed in separate processes. |
| Jagged, Helion, multirow and position | 21 passed. The full [position](#position-embeddings), [BMM](#jagged-matrix-multiplication) and [concat](#jagged-tensor-api) storage tests passed separately. Eight additional full packing grids matched FP64 exactly. |
| Fake tracing, HSTU Ultra and preprocessing helpers | 13 passed |
| AOT packaging | One passed, covering all AOT wrapper modules |
| STU | Three passed, covering 121 examples with precision flags restored between tests |
| [Dynamic STU, HSTU Ultra and DLRM-HSTU](README.md#complete-module-tests) | Two dynamic STU methods passed across 28 examples. Five HSTU Ultra methods passed, including the full-layer training comparison. Three DLRM-HSTU tests passed with TorchRec. |
| Attention | 1,200 examples passed. Training, delta inference and cache consistency each had 200 cases with and 200 without TMA. Two more 64-sequence storage tests passed with [managed memory](README.md#storage-tests-above-device-capacity), four examples per test. Both [single-sequence FP64 checks](#hstu-attention) at 32,800 tokens passed. |
| Composed preprocessing and attention | 150 examples passed, including all four combinations of recomputing UVQK and the normalized input |
| HSTU output projection | The 1.5-million-row storage test passed with 41.51 GiB peak allocation. [One failing method](#fused-normalization-gating-and-dropout). Eight of 96 flag combinations missed the BF16 forward assertion. All six gradients per failing case passed separate FP64 checks. |

## Compiler follow-up

The links below lead to exact commands and the local changes used
to obtain a correct comparison. The first eight entries have standalone
Triton examples under [repros](repros/). None of these paths requires
a compiler change to run the integrated case on the validation host.

| Area | IDs | Observation and next check |
|---|---|---|
| [Passive casts](#fp8-side-outputs-and-training-precision) | 9, 10, 11 | A dead FP8 side output crashes reverse compilation. Check whether the passive cast can be removed before AD. |
| [Loop replay](#hstu-attention) | 22, 23 | Moving a guard into the loads eliminated over 1 MiB of scratch per program for 22. Investigate reloading immutable tiles through control flow and the persistent loop. |
| [Loop-carried pointers](#jagged-matrix-multiplication) | 41 | Indexing from immutable bases eliminated a 390 GiB allocation on the full grid. Investigate rematerializing these addresses in reverse. |
| [Loop bounds and scheduling](#matrix-product-constraints) | 1, 4, 41, 89 | A runtime K can exceed the tape offset range. A valid forward tile can require more shared memory than the GPU provides in reverse. |
| [Pointer and descriptor activity](#persistent-gemm-investigation) | 4, 44, 73 | Host descriptors cannot carry activity. Device descriptor output omission works on dev33. A [loop](#validation-and-limitations) or [pointer selection](#jagged-tensor-api) can still keep an omitted output live. |
| [External function rules](#normalization-and-math-primitives) | 22, 23, 37, 75, 80 | Two fast libdevice functions and approximate division still need reverse rules. External reciprocal square root now works in dev33. |
| [Disjoint output masks](#jagged-tensor-api) | 69, 71 | Three masked stores to one address prevent borrowing the seed. At 2.18 billion FP32 elements a private copy costs 8.13 GiB. Check whether the masks partition the active lanes. |
| [Early returns](#jagged-packing) | 46, 49, 52, 55 | Inlined returns leave operations that fail to parse. Test structured lowering of early exits. |
| [Read-only cotangents](#jagged-packing) | 50, 51, 56, 57, 58 | A branch around the stores can retain both seed clears. Check equivalent per-access masks and a top-level early exit. |
| [Local gradient precision](#jagged-matrix-multiplication) | 41 | FP32 gradient storage can still receive a narrow tile sum. Follow casts and singleton axes through reverse broadcast reductions. |
| [Accumulation precision](#normalization-and-math-primitives) | 1, 29, 30, 34, 37, 41, 44, 75, 80 | Shared gradients can require wider accumulation or fewer separately rounded partials. See the [BF16 projection](#full-hstu-output-projection) for the effect on a downstream cotangent. |

See [local memory and scratch](#local-memory-and-scratch) for measured
allocation sizes and commands that identify the largest contributors.

The [position reduction](#position-embeddings), [packed attention strides
and diagonal](#hstu-attention), [Philox counters](#fp8-side-outputs-and-training-precision)
and [projection activation](#fused-normalization-gating-and-dropout)
are discrepancies in the reference library. They need separate treatment
when interpreting correctness failures.

### Local memory and scratch

On dev38 the 69 updated configuration and dtype combinations all
reported zero local bytes per thread and zero global scratch. The
[hardware profiles](performance.md) also measure local traffic on
the selected launches. The table below preserves the original
allocations for comparison.

In the [original dev33 FP32 run](VALIDATION.md), 123 of the 128 generated reverse
launches used zero global scratch. The exceptions were the three
persistent addmm variants (4) and the two persistent attention variants
(23). The largest allocation in that run was 108,624 bytes per program for
`hstu-persistent/context-window`.

The `spills` field is Triton's `n_spills`. In this build, the NVIDIA
driver wrapper reads `CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES` and divides it
by four. The following per-thread local allocations are worth examining
even though each kernel uses zero global scratch. These are allocated
sizes. Measuring actual traffic would require profiling.

| Operator and configuration | ID | Generated local bytes/thread | Handwritten backward |
|---|---:|---:|---|
| `helion-split/default` | 58 | 4,120 | Zero on the concat launch |
| `jagged-bmm/transposed` | 41 | 2,360 | Zero on both Triton launches |
| `fp8-addmm-surrogate/tail` | 12 | 2,320 | ATen operations, no comparable Triton metadata |

The first case is a single gather/scatter comparison. Check the lifetime
of index tiles and the generated reverse schedule there first. To
reproduce the metadata without collecting timings, run the following.

```sh
python run-benchmark.py generative-recommenders --op helion-split --check-only
python run-benchmark.py generative-recommenders --op jagged-bmm --config transposed --check-only
python run-benchmark.py generative-recommenders --op fp8-addmm-surrogate --config tail --check-only
```

## Primal candidates

| ID | Source | Case | Handwritten backward | Status | Scope |
|---:|---|---|---|---|---|
| 1 | [`_addmm_fwd`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_addmm.py#L525) | `addmm` | torch.mm ×2, optional sum | tested ([`cc7c946`](https://github.com/vimarsh6739/generative-recommenders/commit/cc7c9462ba11cb470e9ef5d48ddc0d88439c4448), projection [`329ae96`](https://github.com/vimarsh6739/generative-recommenders/commit/329ae96bbf050068c8ffa82d1ecfca656cfd2b27)) | Generic tiled GEMM. Matrix and vector bias. |
| 4 | [`_addmm_fwd_tma_persistent`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_addmm.py#L705) | `addmm-tma` | same as 1 | tested ([`7f3c44e`](https://github.com/vimarsh6739/generative-recommenders/commit/7f3c44ea50164a9a7290533e465ef1cd89f6c96f), waves [`9ca849e`](https://github.com/vimarsh6739/generative-recommenders/commit/9ca849e57e657dc51a33b184c3bb17b45a01666f), dev33 [`e1bf1b8`](https://github.com/vimarsh6739/generative-recommenders/commit/e1bf1b839167211f27fee079146de88b7acabc87), cache [`8d15b9b`](https://github.com/vimarsh6739/generative-recommenders/commit/8d15b9bd6532311ecfa2cadbeb1b8e6c03b82568)) | SM100 descriptor dispatch. Tested explicit non-warp-specialized TMA on SM120. |
| 5 | [`_addmm_fwd_tma_ws`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_addmm.py#L807) | `addmm-tlx` | same math as 1 | TLX unavailable | TLX warp specialization. Explicit forward only. |
| 6 | [`_addmm_fwd_tma_ws_persistent`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_addmm.py#L985) | `addmm-tlx-persistent` | same as 1 | TLX unavailable | TLX persistent dispatch. |
| 10 | [`_layer_norm_fp8_quantize_kernel`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_fp8.py#L92) | `fp8-layer-norm` | 77 + 79 | tested ([`a797daf`](https://github.com/vimarsh6739/generative-recommenders/commit/a797daf8123d6f946ff02c9ca341a24bf30c0d96)) | Only full precision Y carries a training seed. FP8 and scale are metadata. |
| 11 | [`_hstu_output_fp8_quantize_kernel`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_fp8.py#L256) | `fp8-hstu-output` | 32 + 33 | tested ([`f57cfb9`](https://github.com/vimarsh6739/generative-recommenders/commit/f57cfb98837dfc6aa72b2ee2e0adbacf6d851c19)) | FP8 side output. Fused replay in HSTU projection, full precision training path. |
| 12 | [`_fp8_rowwise_addmm_kernel`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_fp8.py#L555) | `fp8-addmm-surrogate` | torch.mm ×2, sum_to_size | tested surrogate ([`5ac42ee`](https://github.com/vimarsh6739/generative-recommenders/commit/5ac42ee41e28d6cb576b5b1496426ec6d4e8b2f1), projection [`369f21c`](https://github.com/vimarsh6739/generative-recommenders/commit/369f21cdb471bb5107a45c895afda2eed257d99e)) | Full precision surrogate gradients use two inputs absent from the FP8 kernel. |
| 22 | [`_hstu_attn_fwd`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_hstu_attention.py#L1677) | `hstu-attention` | 26 | tested ([`fce934c`](https://github.com/vimarsh6739/generative-recommenders/commit/fce934c3d8174be367b0e2479709c3f9fc1fa5fa)) | Ragged attention, masked loops. Delta query is an inference specialization. |
| 23 | [`_hstu_attn_fwd_persistent`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_hstu_attention.py#L1825) | `hstu-persistent` | 26 (same math) | tested ([`7161294`](https://github.com/vimarsh6739/generative-recommenders/commit/7161294e99d7175aaa5d01c3c4acb474b69ab64b)) | Persistent grid with no host launch in this checkout. |
| 29 | [`_ln_mul_dropout_fwd_rng`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_hstu_linear.py#L166) | `ln-dropout-rng` | 31 + 33 | tested ([`22d8a82`](https://github.com/vimarsh6739/generative-recommenders/commit/22d8a82226206ea7c46223f1352a9d0088db8111)) | 28 generates a packed mask before the primal. Backward reuses that mask. |
| 30 | [`_ln_mul_dropout_fwd`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_hstu_linear.py#L393) | `ln-dropout` | 32 + 33 | tested ([`5496c43`](https://github.com/vimarsh6739/generative-recommenders/commit/5496c4308a5d9cd0a247e3658c938139514d0970)) | Inline RNG. RMS, activation, concat, dropout and Y replay are configurations. |
| 34 | [`_group_norm_mul_dropout_fwd`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_hstu_linear.py#L1767) | `group-dropout` | 35 + 36 | tested ([`74dfc4a`](https://github.com/vimarsh6739/generative-recommenders/commit/74dfc4a6c163658cb3df3c6b82bd2f6dde31b5eb)) | Group norm with optional replay. |
| 37 | [`_helion_ln_mul_dropout_fwd`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_hstu_linear.py#L2626) | `helion-dropout` | 38 + 39 | tested ([`fb7298f`](https://github.com/vimarsh6739/generative-recommenders/commit/fb7298f7471dcc9972cd006db01278cea41c127a), dev33 [`f8e2597`](https://github.com/vimarsh6739/generative-recommenders/commit/f8e25973e5ae772c3e63c6e9c906dbecdf7e8861)) | Checked-in Triton generated by Helion. |
| 41 | [`jagged_dense_bmm_broadcast_add_kernel`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_jagged.py#L370) | `jagged-bmm` | 41 + 42 or 43 | tested ([`d99a089`](https://github.com/vimarsh6739/generative-recommenders/commit/d99a08981c6102e5774772a20f93940dfda42dcc), full grid [`d7861a5`](https://github.com/vimarsh6739/generative-recommenders/commit/d7861a5757095f614c7d27182f7959d2bf1454e3)) | With or without bias. The split-K variant reduces partials with FP32 atomics. |
| 44 | [`jagged_dense_broadcast_add_kernel`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_jagged.py#L875) | `broadcast-add` | 45 + identity | tested ([`94d3e65`](https://github.com/vimarsh6739/generative-recommenders/commit/94d3e6504ee653cb45bfd4da50379e01c20b36be)) | Broadcast with per-segment reductions. |
| 47 | [`concat_2D_jagged`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_jagged.py#L1540) | `concat` | 50 | tested ([`5671cb8`](https://github.com/vimarsh6739/generative-recommenders/commit/5671cb8a13bc920a64125b1f3d33a85d8887d987)) | Single row, optional dense side or replace. |
| 48 | [`concat_2D_jagged_jagged_w_prefix`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_jagged.py#L1578) | `concat-prefix` | 51 | tested ([`feddf0a`](https://github.com/vimarsh6739/generative-recommenders/commit/feddf0a14b3a7311b74a8c900b7b66ca02149d6c)) | Move a prefix from B to the front. |
| 50 | [`split_2D_jagged`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_jagged.py#L1689) | `split` | 47 | tested ([`98bd833`](https://github.com/vimarsh6739/generative-recommenders/commit/98bd8331cb18a2b9042bafa92c528c2b08661337), packed [`3ab7ef0`](https://github.com/vimarsh6739/generative-recommenders/commit/3ab7ef0cfc95e1de7b375865fd8ff2e8bbadf167)) | Two seeds or an inactive left side. |
| 51 | [`split_2D_jagged_jagged_w_prefix`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_jagged.py#L1725) | `split-prefix` | 48 | tested ([`16b86c1`](https://github.com/vimarsh6739/generative-recommenders/commit/16b86c19e8a3363f52e625ce72f28541cbb96130), packed [`b5364e3`](https://github.com/vimarsh6739/generative-recommenders/commit/b5364e359bbe7bf1d519ae8f1474d6b65414c222)) | Right prefix and optional skip-left. |
| 53 | [`concat_2D_jagged_multirow`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_jagged.py#L2568) | `concat-multi` | 56 | tested ([`debf97c`](https://github.com/vimarsh6739/generative-recommenders/commit/debf97cca74044826728cecfac5700f884404ad4)) | Multirow schedule and replace. |
| 54 | [`concat_2D_jagged_jagged_w_prefix_multirow`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_jagged.py#L2614) | `concat-prefix-multi` | 57 | tested ([`76dc24c`](https://github.com/vimarsh6739/generative-recommenders/commit/76dc24c810d34e35ffd5344bd8f1c7fa8ba64815)) | Multirow schedule, prefix. |
| 56 | [`split_2D_jagged_multirow`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_jagged.py#L2747) | `split-multi` | 53 | tested ([`8a6a14b`](https://github.com/vimarsh6739/generative-recommenders/commit/8a6a14b509013854942d32b464f889f0c40070d7), packed [`697ab86`](https://github.com/vimarsh6739/generative-recommenders/commit/697ab86e366517966167a38e5a6d733e28bd28c6)) | Multirow schedule, optional skip-left. |
| 57 | [`split_2D_jagged_jagged_w_prefix_multirow`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_jagged.py#L2791) | `split-prefix-multi` | 54 | tested ([`c76163b`](https://github.com/vimarsh6739/generative-recommenders/commit/c76163b418d4d0a2f44cd6f44071d94df10d75bb), packed [`534708e`](https://github.com/vimarsh6739/generative-recommenders/commit/534708e3a77b092c8482ea8ce0ad329417ca7f3c)) | Multirow schedule, prefix and optional skip-left. |
| 58 | [`_helion_split_2d_jagged_kernel`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_jagged.py#L2839) | `helion-split` | 47 or 53 | tested ([`35bce4c`](https://github.com/vimarsh6739/generative-recommenders/commit/35bce4c7873296abfbca2ea53e493984eba53b91), packed [`d257f1a`](https://github.com/vimarsh6739/generative-recommenders/commit/d257f1a00945bfea5d7e1fa2e574c01ef21b3e0a)) | Also used for Helion concat backward. |
| 62 | [`_concat_2D_jagged_jagged_lb_fwd`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_jagged_lb.py#L111) | `concat-lb` | 64 | tested ([`4af606f`](https://github.com/vimarsh6739/generative-recommenders/commit/4af606fd8f136b4d487181d9dac483534e9a0f34)) | Load balanced, optional replace. |
| 64 | [`_concat_2D_jagged_jagged_lb_bwd`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_jagged_lb.py#L325) | `split-lb` | 62 | tested ([`c940473`](https://github.com/vimarsh6739/generative-recommenders/commit/c940473fd40463c75169d2ed7240c114bda7c9a8), packed [`efa178f`](https://github.com/vimarsh6739/generative-recommenders/commit/efa178f2eef1c79ea1c519f87f8e6425ebf5b4ee)) | Also a primal via triton_split_2D_jagged_jagged_lb_fwd. |
| 67 | [`_jagged_reverse_kernel`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_jagged_reverse.py#L106) | `jagged-reverse` | 67 | tested ([`2c6170b`](https://github.com/vimarsh6739/generative-recommenders/commit/2c6170bbc2cbe317125849d29ec9da43e08a3c6f)) | Self inverse on mapped rows. Padding rows have zero derivative. |
| 69 | [`concat_2D_jagged_multirow`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_jagged_tensors.py#L410) | `tensor-concat-multi` | 71 | tested ([`62f62b4`](https://github.com/vimarsh6739/generative-recommenders/commit/62f62b42d19c5b0b97f044f8b305152030da8853), tracing [`a5f53e4`](https://github.com/vimarsh6739/generative-recommenders/commit/a5f53e40b9476307cd68a96d8ee9b7bbae441eb8)) | Separate jagged_tensors implementation and launcher. |
| 71 | [`split_2D_jagged_multirow`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_jagged_tensors.py#L538) | `tensor-split-multi` | 69 | tested ([`d55c1df`](https://github.com/vimarsh6739/generative-recommenders/commit/d55c1dfcfac7f85bd5c7daf5375facd8c86d3290), tracing [`4343732`](https://github.com/vimarsh6739/generative-recommenders/commit/43437323cad177a96a83f8d845ad957b25bb4067), packed [`54f7dab`](https://github.com/vimarsh6739/generative-recommenders/commit/54f7dab0159aa1aadf6abac4806d340efd4e5e2b)) | Two outputs, optional skip-left. |
| 72 | [`_concat_2D_jagged`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_jagged_tensors.py#L579) | `tensor-concat` | 73 | tested ([`0d2b2a5`](https://github.com/vimarsh6739/generative-recommenders/commit/0d2b2a53e1f6323460b663456460c6b9f063ff60), tracing [`a5f53e4`](https://github.com/vimarsh6739/generative-recommenders/commit/a5f53e40b9476307cd68a96d8ee9b7bbae441eb8)) | Separate jagged_tensors single-row implementation. |
| 73 | [`_split_2D_jagged`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_jagged_tensors.py#L637) | `tensor-split` | 72 | tested ([`93bc51f`](https://github.com/vimarsh6739/generative-recommenders/commit/93bc51f2574c51ebc4b97efa14e3cd3e0617116b), tracing [`4343732`](https://github.com/vimarsh6739/generative-recommenders/commit/43437323cad177a96a83f8d845ad957b25bb4067), packed [`54c7bd7`](https://github.com/vimarsh6739/generative-recommenders/commit/54c7bd7460245638db0d4bad3917f6795aab3653)) | Two outputs, explicit totals. |
| 74 | [`_layer_norm_fwd`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_layer_norm.py#L113) | `layer-norm` | 76 | tested ([`225052b`](https://github.com/vimarsh6739/generative-recommenders/commit/225052b05ad84c7a82dc3dc7a244e9be5b38635e)) | No affine parameters. |
| 75 | [`_weighted_layer_norm_fwd`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_layer_norm.py#L248) | `weighted-layer-norm` | 77 or 78 + 79 | tested ([`3229218`](https://github.com/vimarsh6739/generative-recommenders/commit/32292187ba4a61559b44e67cf5bef4cb50d7810c), accumulation [`532885f`](https://github.com/vimarsh6739/generative-recommenders/commit/532885f8a1823011ed2f673668f3739eeca13bd8), dev33 [`448f2fe`](https://github.com/vimarsh6739/generative-recommenders/commit/448f2fe9f263cef861f576b59f121fb2cea8caae)) | Swish is a specialization. Reductions and saved statistics. |
| 80 | [`_weighted_rms_norm_fwd`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_layer_norm.py#L1182) | `rms-norm` | 82 + 83 | tested ([`41609cd`](https://github.com/vimarsh6739/generative-recommenders/commit/41609cdf4e4febdda524aaa06e597a392042035c)) | SiLU and per-head striding are configurations. |
| 84 | [`_add_timestamp_position_embeddings_kernel`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_position.py#L66) | `position` | 85 ×2 + identity | tested ([`bc2f622`](https://github.com/vimarsh6739/generative-recommenders/commit/bc2f6221d1ebea86d50f0707940d0c7590c6536b), tracing [`ddaf6af`](https://github.com/vimarsh6739/generative-recommenders/commit/ddaf6af0dc1cdab2aa3c9345763712edd5fe6585), storage test [`04b6508`](https://github.com/vimarsh6739/generative-recommenders/commit/04b6508d51751c36314ab1c8ac6ae355ed1a53d6)) | Two sorted index streams, two shared tables. |
| 89 | [`_addmm_fwd`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton_aot/triton_addmm.py#L151) | `aot-addmm` | torch.mm ×2, optional sum | tested ([`c798bab`](https://github.com/vimarsh6739/generative-recommenders/commit/c798bababbaf555207bd0c05915c954c9d2f73b3)) | Separate Triton source in triton_aot. |

## Backward-only kernels

| ID | Source | Role or callers | Comparison status |
|---:|---|---|---|
| 8 | [`_colsum_kernel`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_colsum_finalize.py#L38) | CuTeDSL RO-norm backward postpass for dW and dG | CuTeDSL forward outside the Triton comparison. |
| 26 | [`_hstu_attn_bwd`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_hstu_attention.py#L2503) | 22, also used as reference for 23 | Paired with the row and persistent grids. See the attention validation below. |
| 31 | [`_ln_mul_dropout_bwd_dx_du_rng`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_hstu_linear.py#L533) | 29 | Packed mask from 28. Includes optional Y reconstruction. |
| 32 | [`_ln_mul_dropout_bwd_dx_du`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_hstu_linear.py#L769) | 30 or 11 | Includes optional Y reconstruction. See the counter discrepancies below. |
| 33 | [`_ln_mul_dropout_bwd_dwdb`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_hstu_linear.py#L1024) | 31 and 32 partial reductions | Measured with its producer in 29, 30 and 11. |
| 35 | [`_group_norm_mul_dropout_bwd_dx_du`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_hstu_linear.py#L1858) | 34 | Includes optional Y reconstruction in the group specialization. |
| 36 | [`_group_norm_bwd_dwdb`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_hstu_linear.py#L2223) | 35 partial reduction | Measured with 35. |
| 38 | [`_helion_ln_mul_dropout_bwd_dx_du`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_hstu_linear.py#L2799) | 37 | Includes optional Y reconstruction in Helion. |
| 39 | [`_helion_ln_mul_dropout_bwd_dwdb`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_hstu_linear.py#L2960) | 38 partial reduction | Measured with 38. |
| 40 | [`_copy_u_grad_and_column_sum_kernel`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_hstu_preprocess_bwd.py#L27) | CUDA preprocessing backward copies dU and partially reduces projection bias | CUDA forward outside the Triton comparison. |
| 42 | [`_jagged_jagged_bmm_reduce_sum`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_jagged.py#L493) | 41 dense + bias | Measured with the jagged gradient in 41. |
| 43 | [`_jagged_jagged_bmm_reduce_sum_splitk`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_jagged.py#L642) | 41 alternative split-K | Adds split-K partials atomically, measured with the jagged gradient and final copies. |
| 45 | [`jagged_reduce_sum`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_jagged.py#L928) | 44 dense gradient | Single reference launch in 44. The other gradient is an alias. |
| 76 | [`_layer_norm_bwd_dx`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_layer_norm.py#L334) | 74 | Single reference launch in 74. |
| 77 | [`_weighted_layer_norm_bwd_dx`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_layer_norm.py#L377) | 75 or 10 | Measured with 79 for 75 and 10. |
| 78 | [`_weighted_layer_norm_bwd_large_n`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_layer_norm.py#L561) | 75 large row count | Measured with 79 in the large-row case for 75. |
| 79 | [`_layer_norm_bwd_dwdb`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_layer_norm.py#L657) | 77 and 78 partial reductions | Measured with 77 or 78. |
| 81 | [`_weighted_rms_norm_bwd_dx`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_layer_norm.py#L1250) | 80 unused legacy lock-based variant | No host call at the pin. No separate comparison. |
| 82 | [`_weighted_rms_norm_bwd`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_layer_norm.py#L1316) | 80, optional SiLU | Measured with 83 in 80. |
| 83 | [`_rms_norm_bwd_dwdb`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_layer_norm.py#L1432) | 82 partial reduction | Measured with 82. |
| 85 | [`_add_embeddings_bwd_kernel`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_position.py#L191) | 84 table reductions | Two launches and sorted indices in 84. See the mixed-precision discrepancy below. |

## Other entry points

| ID | Source | Role or callers |
|---:|---|---|
| 9 | [`_quantize_fp8_per_row_kernel`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_fp8.py#L40) | Forward only. Scale VJP validated as `fp8-row-scale` ([`ba731b5`](https://github.com/vimarsh6739/generative-recommenders/commit/ba731b543d3fc614ea3556b7c4f89c795db27b95)). Discrete codes passive. Output pitch fixed in [`921aaf9`](https://github.com/vimarsh6739/generative-recommenders/commit/921aaf937eac2d0d035779e568b7fd1025354dc5). |
| 28 | [`_generate_random_mask`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_hstu_linear.py#L109) | Passive randomness only |
| 87 | [`_swiglu_fwd_tma_ws_persistent`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_swiglu.py#L125) | Forward only in the reference. TLX extension and datacenter Blackwell required. |
| 88 | [`_swiglu_fwd_kernel`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_swiglu.py#L598) | Forward only in the reference. Supplemental VTC gradient tested as `swiglu` ([`61fe0c0`](https://github.com/vimarsh6739/generative-recommenders/commit/61fe0c093c1f0045e3f9acef8756de6ea92ae32e)). |

## Inline JIT helpers

| ID | Source | Direct caller IDs | Comparison status |
|---:|---|---|---|
| 2 | [`_compute_pid`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_addmm.py#L622) | 3, 6 | Passive tile IDs for 4 through 3. The call in TLX 6 is blocked. |
| 3 | [`_addmm_persistent_tile_body`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_addmm.py#L632) | 4 | Differentiated inside 4 with device descriptors. Same reference product as 1. |
| 7 | [`acc_dq`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_attention_utils.py#L28) | 24 | Only in reference backward 26 through 24 and 25. Accumulates query gradients. |
| 13 | [`_hstu_attn_fwd_one_block`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_hstu_attention.py#L379) | 14 | Inlined in both attention pullbacks through 14. Compared with 26. |
| 14 | [`_hstu_attn_fwd_compute`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_hstu_attention.py#L476) | 22, 23 | Shared row computation differentiated in 22 and 23. Compared with 26. |
| 15 | [`_hstu_attn_fwd_compute_main_loop_tlx`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_hstu_attention.py#L728) | 21 | Blocked TLX branch of 22. The tested specialization takes 14. |
| 16 | [`_hstu_attn_fwd_compute_main_loop_tlx_pipelined`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_hstu_attention.py#L855) | 21 | Blocked TLX branch of 22. The tested specialization takes 14. |
| 17 | [`_hstu_attn_fwd_load_K_or_V`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_hstu_attention.py#L1085) | 20 | Blocked TLX branch of 22. The tested specialization takes 14. |
| 18 | [`_hstu_attn_fwd_load_Q`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_hstu_attention.py#L1120) | 20 | Blocked TLX branch of 22. The tested specialization takes 14. |
| 19 | [`_hstu_attn_fwd_caculate_range`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_hstu_attention.py#L1167) | 20, 21 | Blocked TLX branch of 22. The tested specialization takes 14. |
| 20 | [`_hstu_attn_fwd_load_Q_K_V`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_hstu_attention.py#L1209) | 21 | Blocked TLX branch of 22. The tested specialization takes 14. |
| 21 | [`_hstu_attn_fwd_compute_tlx`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_hstu_attention.py#L1422) | 22 | Blocked TLX branch of 22. The tested specialization takes 14. |
| 24 | [`_hstu_attn_bwd_one_block`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_hstu_attention.py#L1933) | 25 | Reference only. Part of backward 26 for 22 and 23. |
| 25 | [`_hstu_attn_bwd_one_col_block`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_hstu_attention.py#L2059) | 26 | Reference only. Column traversal in backward 26 for 22 and 23. |
| 27 | [`rand3x`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_hstu_linear.py#L100) | 30, 32, 37, 38 | Passive Philox lanes in 30 and 37. Reference replays them in 32 and 38. |
| 46 | [`concat_2D_jagged_w_prefix`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_jagged.py#L1442) | 47, 48 | Differentiated in 47 and 48. Compared with 50 and 51. |
| 49 | [`split_2D_jagged_w_prefix`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_jagged.py#L1612) | 50, 51 | Differentiated in 50 and 51. Compared with 47 and 48. |
| 52 | [`concat_2D_jagged_w_prefix_multirow`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_jagged.py#L2447) | 53, 54 | Differentiated in 53 and 54. Compared with 56 and 57. |
| 55 | [`split_2D_jagged_w_prefix_multirow`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_jagged.py#L2652) | 56, 57 | Differentiated in 56 and 57. Compared with 53 and 54. |
| 59 | [`_lb_offsets_key`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_jagged_lb.py#L39) | 60, 61 | Passive offset lookup in 62 and 64. |
| 60 | [`_lb_find_batch_bounds`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_jagged_lb.py#L47) | 62, 63 | Passive batch search in 62 and 64. |
| 61 | [`_lb_narrow_batches`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_jagged_lb.py#L83) | 62, 63 | Passive tile narrowing in 62 and 64. |
| 63 | [`_concat_2D_jagged_jagged_lb_bwd_side`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_jagged_lb.py#L222) | 64 | Split gather differentiated in 64. Also computes the reference gradient of 62. |
| 65 | [`_scalar_upper_bound`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_jagged_reverse.py#L47) | 67 | Passive segment lookup in 67. |
| 66 | [`_copy_subtile`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_jagged_reverse.py#L68) | 67 | Differentiated in 67. Compared with the same gather. |
| 68 | [`_concat_2D_jagged_multirow`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_jagged_tensors.py#L310) | 69 | Differentiated in 69. Compared with 71. |
| 70 | [`_split_2D_jagged_multirow`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_jagged_tensors.py#L451) | 71 | Differentiated in 71. Compared with 69. |
| 86 | [`_compute_pid_swiglu`](https://github.com/meta-recsys/generative-recommenders/blob/8f2707d403571aec909c347ebe8abce4f596eb98/generative_recommenders/ops/triton/triton_swiglu.py#L105) | 87 | Passive tile IDs in the blocked TLX-only SwiGLU 87. |

## Validation and limitations

The original validation used a shared RTX 5090 (SM120), VTC dev33 and
the [corresponding Enzyme wheel](README.md#reproducing-the-validation-environment).
The targeted updates use the suite's dev38 pin on the same GPU model.
All seven reverse kernels still come from VTC. These revisions keep
the original forward autotuners. The new tile bounds apply only to the
generated reverse. They require no compiler changes.
We repeated the standalone compiler probes when the suite moved from dev32 to dev33.
Run the commands below from the benchmark root after [setup](README.md).

* **67** keeps the original gather and block selection. The fork retains the
  input and offsets, normalizes strided views for the shared primal/gradient
  strides and supplies a private zeroed gradient. The previous backward called
  the gather again. Five fork test cases include dtype conversions, an empty
  batch and unallocated padding contributions. The paired runner checks
  mapped rows and padding with CPU FP64 and two backward seeds.
* **44** captures the selected tile after the autotuned forward. It saves the
  primal inputs in addition to the offsets and uses the combined reverse
  with an omitted output. The shared dense row accumulates in FP32, as in
  the handwritten reduction. Direct BF16 accumulation lost 0.09375 on one
  test with 71 shared rows. The fork widens that additive argument on replay
  and converts its gradient once. The jagged argument keeps its dtype.
* **44, upstream stride bug**. With padded input rows, the original store
  uses the input's row stride inside the tile even when the output is
  contiguous. `python benchmarks/generative-recommenders/repros/broadcast_stride.py`
  allocates a guard and observes the third row at element 16 instead of 10.
  The fork uses the supplied output stride. Comparisons use contiguous rows.
* **44, loop scratch and pointer analysis**. With a 16 × 79 tile, a runtime
  width and advancing pointers, the default reverse fails with
  `'memref.alloc' op Triton tape exceeds the scratch offset range`.
  A static width alone gives `DuplicatedNoNeed output 'Out' is still used by the derivative`.
  The fork specializes D and indexes each column directly so no output
  pointer crosses the loop edge. The add, masks and tuning candidates are
  unchanged. General opportunities include proving bounded loops and
  eliminating dead loop-carried output pointers. Reproduce without the library
  using the three commands below. The first two are expected to raise and
  the third checks the gradients.

```sh
python benchmarks/generative-recommenders/repros/column_loop.py dynamic
python benchmarks/generative-recommenders/repros/column_loop.py static
python benchmarks/generative-recommenders/repros/column_loop.py indexed
```

### Shared inputs and cotangents

The alias regression checks nine training APIs against FP64 autograd.
A single leaf supplies one or more primal arguments and, where shapes
permit, the output cotangent. The gate and affine tests also pass views
of that leaf as parameters. The check reuses the same graph with the
original cotangent, zeros, its negative and the original again. All nine
passed, including exact input and seed preservation.

```sh
python benchmarks/generative-recommenders/repros/shared_inputs.py
```

### Upstream environment

**Loading generated kernels.** On SM120 with driver 575.57.08 the Triton
3.9 wheel selects its bundled PTX assembler 13.5 by default. Loading a
primal with this toolchain failed in Triton's `_init_handles`. The VTC
dev33 `scripts/check.py` square example exited with SIGILL. The
library-free native reciprocal square root below exited with SIGSEGV
before its first output. Selecting the CUDA 12.9 assembler fixed both.
This appears to be a local driver and toolchain compatibility issue.
It affects the forward, before AD. We used fresh independent caches to
test the two settings. The first invocation may terminate its process.

```sh
ulimit -c 0
p=benchmarks/generative-recommenders/repros/libdevice.py
env -u TRITON_PTXAS_PATH TRITON_CACHE_DIR="$(mktemp -d)" python -X faulthandler "$p" native-rsqrt
TRITON_PTXAS_PATH=/usr/local/cuda-12.9/bin/ptxas TRITON_CACHE_DIR="$(mktemp -d)" python -X faulthandler "$p" native-rsqrt
```

The unmodified reference passed all five `jagged_multirow_test.py` tests.
Its `layer_norm_test.py::LayerNormTest::test_ln` fails in the primal on
Triton 3.9 with `Block pointers have been removed in favor of the tensor descriptor API`.
The original RMS tests unconditionally import the internal Hammer autotuner.

### Jagged packing

* **47, 48, 53, 54** retain the two original inputs and replay the same
  gather. Multirow variants use the tile selected by the autotuned primal
  for that call. Zero-initialized input gradients cover replacement rows
  which receive no contribution. The prefix and dense configurations are
  checked against per-sequence slicing and concatenation, including empty
  segments and non-power-of-two widths.
* **46, 52, control flow**. The inline helper used an early return for
  out-of-bounds tiles. The standalone reproducer below fails when the
  wrapper is differentiated. The returned MLIR includes Enzyme operations
  that Triton cannot parse after an inlined conditional branch. A positive
  guard around the same body keeps the control flow structured. The fork
  uses this form. Lowering early exits in inlined JIT functions is a
  compiler opportunity.
* **62** shares the unmodified load-balanced primal, including its
  pointer selection, tile search and stride alignment, between forward
  and combined reverse. No extra gather or inverse kernel is launched.

```sh
python benchmarks/generative-recommenders/repros/inline_return.py --early  # expected parse error
python benchmarks/generative-recommenders/repros/inline_return.py          # passes
```

Both checkouts passed all 11 legacy concat comparisons, including the
long tile-search configuration. The alternative Helion concat API uses
the same 47 or 53 as the primal and originally launched 58 for backward.
[Commit `38f2098`](https://github.com/vimarsh6739/generative-recommenders/commit/38f209889ad62d3f081e8ff0805381f9c38f63d7) routes it to the corresponding generated reverse and
tests both forward choices. This wrapper is not a new Triton definition.

* **50, 51, 56, 57** retain the input and the two offset arrays. The
  [packed row schedule](#split-kernel-scheduling) gives exclusive input
  ownership to each program. Both single-row and multirow calls omit
  the left store under `SKIP_LEFT` and mark that destination passive.
  The earlier [single-row masks](https://github.com/vimarsh6739/generative-recommenders/commit/b6b429bcc40d075848c45df0d4e322ca367e9326)
  and [multirow masks](https://github.com/vimarsh6739/generative-recommenders/commit/99817377c5101d0d4c52914694613d540a88b79f)
  still protect every access. The forward tuner is unchanged. On packed
  grids, the reverse chooses rows per program by actual input length and
  width. The [small-grid limit](https://github.com/vimarsh6739/generative-recommenders/commit/86bd05ab339410e7a8f9bcd40edfe69e0e8be89c)
  still bounds scalar atomic work on the narrow padded path.
  `python benchmarks/generative-recommenders/repros/split_seeds.py`
  compares masking with a branch. The generated kernel reports no
  read-only seeds for the branch and both A and B for the masks.
  Aliases or alignment can still require a private copy at launch.
* **64** is the split primal behind the load-balanced wrapper. Its
  packed tile searches the combined sequence boundaries. The tile-search
  case makes both inputs longer than four candidate tiles per batch.
  The output-side schedule still handles explicit concat backward and
  replacement. The split reverse writes one zero-initialized gradient.
* **Empty tensors, caller contract**. A null storage pointer in *any*
  argument can prevent VTC from proving that a no-need output is disjoint.
  In the fork a masked-out empty side has a private non-null placeholder
  with a correctly shaped empty gradient. Dense offsets that are unused
  are passed as `None`. A fully empty result skips the reverse launch.
  [Commit `7ce32d8`](https://github.com/vimarsh6739/generative-recommenders/commit/7ce32d8ed0127663b05541efb1d39330a546de08) checks all three concat schedules. From the fork run
  `python -m pytest generative_recommenders/ops/tests/vtc_jagged_test.py`.

* **58** differentiates the Helion-generated Triton entry point. Both
  destinations now share one masked input load per feature tile.
  The flat program ID normally indexes packed input tiles. The
  [earlier sequence schedule](https://github.com/vimarsh6739/generative-recommenders/commit/c72bb584da2988f4b02f0f1ec45da0464efce74c)
  still supports large batches and trailing storage. The public forward
  reads two final offsets on the host, outside backward timing. All
  five upstream Helion checks and the fork tests passed, including shared
  cotangent storage, empty sequences and 2,049-column rows.

### Jagged tensor API

* **69, 71, 72, 73** use the original custom-op boundary and save the
  dispatch choice for their generated reverse. Fake tracing never binds
  fictitious addresses. The runner pins single-row dispatch for 72 and
  73 and checks both source and name. The names of 69 and 71 also occur
  in a different file as 53 and 56. The concat primals are unchanged.
  The two splits use the [packed schedule](#split-kernel-scheduling).
* **73, output elimination.** The original runtime selection between
  destination pointers required private primal outputs and cloned seeds.
  Separate masked stores now let VTC omit both primal outputs and
  borrow disjoint, aligned seeds via `DuplicatedNoNeed.from_seed`.
  The following standalone test still exercises the original pointer
  selection.

```sh
python benchmarks/generative-recommenders/repros/selected_store.py --omit  # expected RequiredPrimal
python benchmarks/generative-recommenders/repros/selected_store.py         # passes
```

**69 and 71, seed preservation.** Multirow concat partitions the output
between three stores for the right prefix, the left side and the right
suffix. Each element is written once. On dev33 the generated kernel
omits `Out`, but the compiler does not establish a read-only seed.
`DuplicatedNoNeed.from_seed` then makes a private copy before launch
even for aligned, contiguous, disjoint cotangents. The ID 72 case
borrows the same kind of seed. Previously, ID 71 had the same limitation
on its right-hand seed. Its prefix and suffix now use a single masked
store, so both seeds are candidates for borrowing. See `vtc_readonly_seeds`
and `vtc_unused_outputs` in the runner JSON.

The standalone probe uses two disjoint masks and the same pointer.
The original form reports no read-only seeds. With a value selection
and a single store it reports `Out`. Both gradients match PyTorch
exactly and both calls preserve the seed. Investigate proving the
stores disjoint before AD. The multirow concat primal is unchanged.

```sh
python benchmarks/generative-recommenders/repros/masked_stores.py
python run-benchmark.py generative-recommenders --op tensor-concat --op tensor-concat-multi \
  --op tensor-split --op tensor-split-multi --check-only
```

**Full packing grids.** All eight combinations of concat and split,
single-row and multirow kernels, and BF16 and FP32 passed an independent
check of every output and input gradient. The dense left side has
130 × 32,768 rows. The right side has lengths from 1 to 10, for
2,181,410,816 elements in the packed tensor. Each sequence is checked
against FP64 PyTorch autograd, with exact comparisons and random
cotangents. After checking outputs the script retains the autograd edges
and releases the output storage. Use `--batch 2` for a small test.

On the previous pin, the ID 73 FP32 check peaked at 40.63 GiB with
private seeds and outputs. With separate masked destinations it peaked
at 24.90 GiB. Both checks used the same dev38 environment and
[validation-only allocator](README.md#storage-tests-above-device-capacity).
The new check also passed with native GPU memory. Both split APIs
passed with the default allocator for 128 and 130 sequences in FP32 and
BF16, including all 2,147,850,752 and 2,181,410,816 elements respectively.
These two grids exercise packed and padded row addressing on opposite
sides of the scan bound.

For concat, the earlier ID 69 FP32 check and the unchanged upstream
large test both used 32.51 GiB, above the device capacity. Those calls
used managed memory. The paired runner always uses the normal allocator.

```sh
p=benchmarks/generative-recommenders/repros
for op in concat split; do
  python "$p/long_packing.py" "$op"
  python "$p/long_packing.py" "$op" --multirow
done
python "$p/long_packing.py" concat --fp32
python "$p/long_packing.py" split --fp32
python "$p/long_packing.py" split --multirow --fp32
export CUDA_HOME=/usr/local/cuda-12.9
python "$p/managed.py" "$p/long_packing.py" concat --multirow --fp32
# Compare peak allocation on this pin and the earlier afcf7cf pin.
python "$p/managed.py" "$p/long_packing.py" split --fp32
```

### Position embeddings

**84** reuses the original two integer index tensors as passive saved
outputs, avoiding both index sorts. It saves the original primal inputs,
uses the autotuned tile and zeroes all three gradients. Table accumulation
uses FP32 as in the reference destinations. As for 44, a static width
and explicit per-iteration offsets replace advancing column pointers.
The log, square-root, interleaved and no-target cases passed the FP64 check
for every output and gradient (maximum relative L2 below 1.8e-7 in the
FP32 run with seed 42). The 20-example upstream test passed too. The
handwritten API returns the sequence gradient by identity, but launches
85 once **per table**. Only whole backward and whole step comparisons
make sense here. The named low-level sorted-index backward is retained
for existing callers. It takes sorted keys and values only and has no
access to the original timestamps or lengths. The autograd wrapper no
longer calls it. The runner checks for a single generated reverse and
rejects any additional Triton backward launch.

**Mixed precision in 85.** The handwritten kernel uses the dtype of the
incoming cotangent for its running sum and only widens at the final
atomic add. This loses small terms before they reach FP32. With 256, 1,
−256 and 29 zeros, a single 32-row BF16 partial gives 0. With 2048, 1,
−2048 and 29 zeros the FP16 partial gives 0. The same kernel with the
same values widened to FP32 and FP64 PyTorch autograd both give 1.
The FP32 table-gradient threshold is unchanged. In the default BF16
case the reference dP and dT relative L2 errors were 0.00456 and 0.00672
with a 32-row tile. The generated table gradients passed all four BF16
cases and all four FP16 cases. Exact errors vary with tuning and atomics.

The position VJP also has a fake implementation that describes only
the three gradient shapes and dtypes. The upstream fake-trace test and
the cold mixed-precision trace passed.

**Full position grid.** The 130 × 32768 × 512 BF16 storage test initially
ran out of memory on a shared GPU. With more free memory both forwards
and the first backward completed. The subsequent `torch.isclose` ran out
of memory trying to allocate another 4.06 GiB. The fork checks the full
shape, then applies the same `torch.testing.assert_close` to consecutive
32,768-row slices in the original argument order with identical thresholds.
The randomized and large tests both pass. The upstream storage test only
compares two calls to the same Triton implementation and skips its second
backward. We also ran the original file byte-for-byte from the reference
pin against the fork with [managed memory](README.md#storage-tests-above-device-capacity).
It passed with 53.04 GiB peak allocation.

A separate check used the full 2,181,038,080-element input with
nonuniform BF16 seeds and FP32 tables. The reference used FP64 autograd
one sequence at a time and accumulated the shared parameters across
sequences. Relative L2 errors were 0.00230 for the output, zero for the
input gradient, 5.54e-9 for the position table and 3.82e-6 for the time
table on the final run. The first time-table measurement was 3.28e-6.
Both orders of atomic updates passed. Peak allocation was 20.51 GiB. Use `--batch 2` for a
small check. The upstream tests need [FBGEMM](README.md#upstream-tests).

```sh
python benchmarks/generative-recommenders/repros/long_position.py
python benchmarks/generative-recommenders/repros/position_reduction.py
# Nonzero exit expected from the handwritten reduction.
python run-benchmark.py generative-recommenders --op position --config all --dtype bfloat16 --check-only
```

### Persistent GEMM investigation

The installed Triton 3.9 build lacks `triton.language.extra.tlx` and
`triton.language.extra.subtile_ops`. The stock persistent path (4)
fails even with warp specialization disabled. Its one-piece epilogue
calls `_split_n_2D`, imported as `None`. The missing helper is the
identity in this configuration. The public VTC binder also rejects
active host-created tensor descriptors as scalars. A standalone device
descriptor copy differentiates with ordinary duplicated output storage.
On dev32, omitting the output raised `RequiredPrimal`. The same
standalone copy and actual persistent multiplication now support
`DuplicatedNoNeed.from_seed` on dev33. The fork no longer allocates
a private output or clones a contiguous seed. **5 and 6** require TLX local memory,
asynchronous tasks and barriers on datacenter Blackwell. Without the
extension the unmodified forward cannot execute. On a TLX-enabled target, the
training wrapper for 6 would still use the VTC pullback for 1 on this
mathematically identical GEMM. We do not count this as differentiation
of the TLX launch. The explicit API for 5 is forward-only.

```sh
python benchmarks/generative-recommenders/repros/descriptor.py          # primal passes, reverse rejects src
python benchmarks/generative-recommenders/repros/descriptor.py --device # both pass for one tile
python benchmarks/generative-recommenders/repros/descriptor.py --device --omit # succeeds with dev33
python -c 'import triton.language.extra.tlx'  # absent on this stack
```

The subsequent probe used the library's persistent tile body, device
descriptors and a static sweep over tile bases with a last-wave guard.
For a 128 × 64 by 64 × 128 multiplication all three gradient errors
were below 1.6e-7 in FP32 and 5e-4 in FP16 (relative L2). On SM120,
explicit warp specialization also hits a two-warp candidate rejected by
Triton. The upstream dispatch predicate targets SM100 through SM103.
The paired TMA case calls the original non-warp-specialized persistent
API directly in both workers. The reference uses the reviewed identity
epilogue port. The fork retains the host descriptor autotuner and
differentiates the same persistent primal through a wrapper with device
descriptors. Its bounded reverse specialization masks only the excess
programs in the final wave. The matrix and vector cases use partial tiles
and the 1541 × 320 output spans 245 reverse tiles on 170 SMs. All three
passed in FP32. The architecture-selected path remains untested on SM100.
The default generated descriptor reverse used 37,888 bytes of global
scratch per program in the earlier dev32 run with an active output.
With dev33 and the omitted output we observed 768 bytes on the default
case and 50,048 bytes on the multi-tile case. The amount depends on
the schedule and shape. See the JSON launch metadata when sizing a grid.

**Persistent addmm tuning key.** Repeating the BF16 check exposed a
caller-side resource failure before AD. Triton 3.9 adds arguments with a
`dtype` attribute to its tuning key. The host tensor descriptors have
no such attribute. The original key also omits `BROADCAST_Y`. A tile
chosen for a vector can then be reused for a matrix bias or a wider dtype.
For M = 131, N = 144, K = 80, the 64 × 256 × 32 tile requires 94,760
bytes of shared memory with a BF16 vector. It requires 127,016 bytes
with a BF16 matrix and 189,480 with an FP32 vector. The SM120 limit
is 101,376. The fork and the temporary reference port both append
`BROADCAST_Y` and the three input dtypes to the four original key fields.
All tile choices, pruning, hooks and arithmetic remain unchanged.
The fork checks the four cache entries after alternating layouts and
dtypes. All three paired configurations pass in all three dtypes.
The first command below seeds the original key with the observed
vector winner and exits nonzero. The next two keep the same winner in
its own entry and check the other specializations against FP64.

```sh
p=benchmarks/generative-recommenders/repros/tma_cache.py
python "$p" upstream-key
python "$p" ref
python "$p" vtc
```

### Matrix product constraints

* **1, 4, 41, 89, loop bounds**. A dynamic K reduction can make
  reverse tape storage exceed the scratch offset range. For 1 and 89
  a JIT wrapper passing K as a constant to the exact original kernel
  suffices. For 41 the primal itself declares K static. The arithmetic
  and its 48 forward tuning candidates are unchanged. The original
  288-candidate dense-gradient reduction remains in the reference.
* **41, scheduling and precision**. A 128 × 256 × 32 tile at 4 warps
  and 3 stages needs 237,568 bytes of shared memory in the standalone
  example and 262,144 in the indexed jagged kernel on SM120. The
  device limit is 101,376 bytes. A 64 × 64 × 32 tile fits. BF16
  block partials can lose 0.25 on the dense gradient and 0.125 on the
  bias in the 224 × 35 by 35 × 47 test. Replaying with FP32 operands
  and rounding once removed both errors on dev33. With dev38 we can
  keep BF16 or FP16 input matrices and accumulate into FP32 across
  programs. See [the broadcast precision probe](#jagged-matrix-multiplication)
  for the remaining issue with rounding within a program. All gradient
  conversions and buffer fills are charged to the generated backward.
* The following standalone probes require no library. The first two
  reproduce the scratch and shared-memory failures. The last two measure
  error against a double-precision contraction, with BF16 or FP32 leaves.

```sh
python benchmarks/generative-recommenders/repros/matmul_loop.py runtime
python benchmarks/generative-recommenders/repros/matmul_loop.py large
python benchmarks/generative-recommenders/repros/matmul_loop.py bf16
python benchmarks/generative-recommenders/repros/matmul_loop.py static
```

### Dense addmm

**1 and 89** retain the original JIT definitions, tuning keys and tile
lists. A static reduction length is passed only when differentiating.
The fork keeps the original bias input for training. The older low-level
callers supply only its rank. They receive the same generated VJP at a
zero bias since this additive operand has no influence on the Jacobian.
Shared input gradients accumulate in FP32. Both definitions passed
vector, matrix, transposed and weight-only FP64 comparisons. The two
20-example upstream mm tests passed. The A100-specific TLX test skips.

**89, precision**. The AOT entry point defaults to TF32 even when the
PyTorch flag is off. On an 83 × 99 by 99 × 127 random FP32 product this
gave 7.65e-4 relative L2 forward error. The existing
`_triton_aot_addmm_fwd(..., allow_tf32=False)` option reduced that to
1.84e-7. Both workers therefore use the explicit IEEE option and the
actual training backward. The training API retains its TF32 default
and has separate low-precision and default-mode tests. All dense addmm
backwards are compared at whole-operation scope because the handwritten
code uses two PyTorch matrix multiplications and an optional sum.

### Normalization and math primitives

* **74** uses masked offsets on the two inputs to the removed block-pointer
  API. The fork looks up the actual tuner entry by width and operand dtypes
  since different forwards can run before a backward. With a matching
  schedule, the original mean and inverse standard deviation are passive
  saved outputs. Combined replay disables their stores for gapped rows
  or missing schedule metadata. Both paths differentiate through the
  statistics. The standard, padded and 1025-wide cases passed with maximum
  relative L2 below 7e-8. The fork tests include interleaved forwards
  and a zero-row batch. The upstream layer-norm tests only exercise affine
  variants.
* **80, 22 and 23**, missing external rules. A pointwise reduction
  to 128 independent values reproduces
  `no reverse derivative for external function` for
  `__nv_fast_fdividef` and `__nv_fast_expf`.
  `tl.fdiv(approx=True)` fails on `tt.approx_divf`.
  Native Triton reciprocal square root, division and exponential all
  differentiate and pass an FP64 oracle. A compiler rewrite or derivative
  rule could remove the need to express the same math using other APIs.
  The commands for `divide`, `exp` and `approx` fail after a correct primal.
  The external `__nv_rsqrtf` failed on dev32 and passes on dev33.
  That allowed us to restore the original primal calls in 37 and 75.

```sh
p=benchmarks/generative-recommenders/repros/libdevice.py
python "$p" rsqrt
python "$p" divide
python "$p" exp
python "$p" approx
python "$p" native-rsqrt
python "$p" native-divide
python "$p" native-exp
```

* **75** covers affine normalization, the Swish gate (raw X times
  sigmoid of the affine result), traceable Swish and the large-row API.
  It uses the original `libdevice_rsqrt`.
  All six paired configurations passed. The large-row case uses 8193
  rows and checks that the reference selects 78 followed by 79.
  [On dev38](https://github.com/vimarsh6739/generative-recommenders/commit/a1360e1dd596bbff2ac15643969608e44452bc03),
  combined reverse without Swish considers a larger tile starting
  at 4,096 rows. It increases the row count only up to 32 rows and
  4,096 elements per program, using eight warps. At 8,193 × 128 this
  gives 257 programs. Each can reduce 32 rows locally before updating
  the two shared gradients. The forward tuner can still pick any
  original candidate. Saved statistics, Swish and the accumulation
  rules below are unchanged. The two public backward variants share
  this implementation. The 4,200,000 × 512 storage test passed.
  [The affine parameter pair](https://github.com/vimarsh6739/generative-recommenders/commit/afcf7cfced7b6bf1a2935b09d855e0f80f0d171e)
  uses grouped PyTorch operations for small conversions and fills.
  The activation gradient stays on its own full-grid initialization.
  Both FP64 accumulation and the returned parameter dtypes are unchanged.
* **80** uses native division for SiLU. The original RMS forward
  signature remains intact, including the per-head case. The shared
  weight shadow is zeroed once. Later heads use a VTC launcher declaring
  only the fresh X gradient zeroed. The in-place API copies the generated
  gradient back to the requested slice of the projection and preserves
  its neighbors. All five paired configurations, both per-head cases
  and all strided-input and cotangent checks passed.
* **75 and 80, reduction precision**. With unit-scale seeds on 1000 × 256,
  different schedules for FP32 tile additions changed a weight gradient
  by 4.96e-5. With 8440 × 36 BF16 inputs and 0.05-scale seeds the
  upstream test intermittently missed the 1e-5 absolute tolerance.
  In eight independent trials for the latter shape, maximum discrepancies
  against double-precision autograd were 1.7e-5 with FP32 additions and
  1.2e-6 with FP64 additions. The fork uses at least FP32 for shared
  parameters and FP64 starting at 256 rows, or at any size for the
  weighted LayerNorm Swish specialization. The primal already converts
  the parameters to FP32 at their loads. Changed specializations use
  combined reverse. A stable reduction across programs could avoid
  double atomics. The threshold is a caller choice for accuracy. Both
  regressions run with unchanged upstream tolerances.
* **75, short Swish reductions**. The increasing cotangent from the
  upstream 37 × 48 fake-trace test exposed cancellation in FP32.
  Nine repeated eager calls with each of five data seeds reproduced
  ten failures in 135 comparisons between launches. Widening the two
  shared shadows reduced the count to zero, with at most 1.21e-7
  relative L2 vs FP64. All three upstream fake traces passed. See
  `vtc_norm_test.py::NormTest::test_swish_short_reduction`.
* Across the normalization tests there were 19 passes and 28 passing
  subtests. Four tests required the internal Hammer tools or SM100.
  Only the Hammer-specific tests are newly guarded against unavailable
  imports. Two additional storage tests passed in separate processes.
  The 4,200,000 × 512 BF16 LayerNorm case crosses the signed 32-bit
  element boundary and reached a peak PyTorch allocation of 16.05 GiB.
  The 2,000,000 × 512 BF16 RMSNorm case peaked at 21.00 GiB. These
  upstream stress methods exercise backward with comparison disabled.
  The smaller paired runs check the numerical results independently.

```sh
cd generative-recommenders-vtc
tests=generative_recommenders/ops/tests
python -m pytest -q --hypothesis-seed=42 "$tests/vtc_norm_test.py" \
  "$tests/rms_norm_test.py" "$tests/layer_norm_test.py" -k 'not large_tensors'
```

### Jagged matrix multiplication

**41** uses the two original BMM training entry points, preserves the
offsets, matrix inputs and optional bias, and differentiates the same
primal with the bias omitted, broadcast, or added elementwise. The
optional native forward dispatch remains. Direct low-level functions
named for backward in the upstream performance tools remain available,
but the training API always uses the generated VJP.

**Reverse scheduling on dev38.** A 64 × 64 × 32 tile made both
gradient products live together and spilled on small matrices. The
[updated launcher](https://github.com/vimarsh6739/generative-recommenders/commit/5ae52aedc3915032e3050f47dcc478ab6d5bf380)
estimates grid size in 32 × 32 tiles across batches. Below 128 tiles
it uses 16 × 16 × 32 and two warps to expose more parallel work. For
larger grids it uses 64 × 32 × 32 and eight warps to share the row
reduction. Both schedules use one stage. The 48 primal candidates
and all handwritten reference choices are unchanged.

The FP16 and BF16 products use the original operand types and explicit
FP32 gradient buffers. For a packed transposed matrix the caller binds
the contiguous physical views of the matrix and its gradient together,
and passes the original logical strides. Arbitrary gapped views are
materialized once. The public gradients return in their input types.
The generated derivative still accumulates through the K loop. No
caller-managed tape or separate derivative was introduced.

[Small BMM gradients](https://github.com/vimarsh6739/generative-recommenders/commit/c08428273ba204c0c410c7f16ebbec52c896c32e)
use PyTorch `_foreach_zero_` for initialization and `_foreach_copy_` for
homogeneous conversions. Each buffer still owns its entire allocation.
A single PyTorch multi-tensor launch can underutilize the GPU for a large
matrix. Groups with any member above 16,384 elements retain independent
fills and casts. Mixed conversions also retain the original per-output
casts. Layout checks cover gapped, transposed, expanded and shared inputs.
The randomized test, storage tests and per-sequence FP64 autograd check
at 130 × 32768 × 512 passed with the grouped path enabled.

**Broadcast precision on dev38.** A wide gradient destination alone
can leave a narrow tile reduction. In the reproducer the cotangents in
one column are 256, 1 and −256 for BF16, or 2048, 1 and −2048 for FP16.
The first two share a tile. With `b[None, :].to(tl.float32)` the
partial rounds before reaching the FP32 destination, giving zero
instead of one. Moving the same cast before the singleton dimension
preserves the forward values and keeps the partial wide for a nonempty
product. With K = 0 there is no FP32 product, so the caller also
widens the seed. Both paths give one exactly. A compiler rewrite
could keep the reduction wide through shape-only operations and
casts, including a pure broadcast. The standalone probe checks the
forward and corrected variants against FP64 and prints the controls.

```sh
python benchmarks/generative-recommenders/repros/bmm_bias.py
```

**Original dev33 results.** All five BF16 and FP16 cases passed.
In the default configuration the largest relative L2
errors were 0.00177 and 0.000223, respectively, in the bias gradient.
The 20-example upstream method and five fork regressions passed, including
transposed weights, strided seeds, an empty segment and zero K. The first
paired broadcast case passed at maximum relative L2 1.44e-7 for VTC and
1.87e-7 for the reference. All four remaining pairs passed. The largest error was in the split-K case,
about 4.81e-7 for VTC and 2.33e-6 for the reference on the final grid. The split-K
reference accumulates into FP32 buffers with atomics and copies the
results to their destination dtypes. The original graph timer included both copies.

**41, loop-carried pointers**. With a static reduction length the
generated code initially kept 98,304 global scratch bytes per program
for the default shape. For K = 512 this rose to 786,432 bytes. The
original 130 × 32,768 × 512 grid launched 8 × 512 × 130 programs and
would allocate 390 GiB even with most sequences empty. The fork now computes
both addresses from fixed base pointers and the loop index. The
matrix offset uses 64-bit arithmetic. Masks, arithmetic and the 48
forward tuning candidates are unchanged. This eliminates the scratch
allocation. The fork regression uses a full first sequence, 128 empty
sequences and a 17-row final sequence. It checks the output, all three
gradients and exact zeros on the empty segments. All 15 combinations of
the five registered shapes and three dtypes passed the numerical and
replay checks with zero global scratch in the generated reverse.

The library-free reproducer reports 786,432 and zero bytes per program
respectively. Both versions agreed with FP64 with maximum absolute
error 1.34e-5. A compiler pass recognizing affine pointer recurrences
or rematerializing immutable loads could remove this need to rewrite
the primal.

```sh
p=benchmarks/generative-recommenders/repros/matmul_loop.py
python "$p" static --k 512
python "$p" static --k 512 --indexed
```

For the full kernel at a fixed tile use the following commands.

```sh
p=benchmarks/generative-recommenders/repros/jagged_bmm_tile.py
python "$p" --runtime-k  # reference K, expected scratch error
python "$p" --large      # expected SM120 shared memory error
python "$p" --bf16       # measure direct BF16 accumulation
python "$p"              # verify FP32 accumulation
```

**Storage and accuracy at full size.** The upstream storage test calls
the same Triton function twice. After the scratch fix both backwards
fit, but comparing the whole result at once exhausted memory in
`torch.isclose`. The fork compares every output and jagged-gradient
row in blocks of 32,768 at the original tolerances. It also releases
each graph or output after its final use. The upstream method passed.
The unchanged test file from the pin also passed against the fork with
[managed memory](README.md#storage-tests-above-device-capacity) and
49.65 GiB peak allocation on dev33.

On dev38 we repeated the unmodified upstream test from the reference
pin with the managed pool. Peak allocation was 50.80 GiB. The fork
version peaked at 21.19 GiB. The 20-example randomized upstream test
and six fork regressions also passed. Managed allocations are confined
to correctness runs.

The independent check runs the full grid with 130 random lengths,
2,153,430 rows, transposed weights, bias and a random cotangent scaled
by 0.01. It differentiates each sequence with PyTorch FP64 and combines
the error norms over all elements. The maximum relative L2 among the
output and three gradients was 4.05e-7 in FP32 and 0.00167 in BF16.
Peak allocation was below 18 GiB. Use `--batch 2` for a small check.

```sh
p=benchmarks/generative-recommenders/repros/long_bmm.py
python "$p"
python "$p" --bf16
```

### HSTU attention

**22** retains the original row-wise forward grid, masking rules, target
diagonal, tuning candidates, inference specialization and fast libdevice
functions. The Triton 3.9 port in both arms replaces block pointers with
explicit offsets and masked loads. On the fork, pointers are indexed from
the start of each sequence and the tile loops count from zero. Reverse
uses the same primal with a power-of-two bound on the ragged interval,
16 × 16 tiles, masked K/V loads and native division and exponential for
SiLU. The forward still uses its original dynamic bounds. Q/K/V shadows
accumulate in FP32 and the replay casts at each load to keep the original
dot types. Copies into the requested destination views allow the fused
preprocessing caller to write a single packed allocation. The earlier backward
graph measurement included these copies and gradient initialization.

The initial paired 4-sequence case matched FP64 to 1.87e-7 relative L2
or better in all outputs and gradients. The 128-wide, 548-token probe
also passed with zero global scratch. All eight paired cases passed with
maximum relative L2 2.77e-7, including sorting, context, targets, full
attention near the tail, TMA forward and value-only activity. The TMA case
uses the original descriptor forward and replays with equivalent pointer
loads for the derivative. All eight ordinary attention VJPs
reported zero scratch. All ten paired cases for 22 and 23 also passed
at both BF16 and FP16. The six attention properties each passed 200
upstream examples on dev33. These cover training, delta inference and
cache consistency with and without TMA. Another 150 composed
preprocessing examples passed the original output and gradient
assertions, including the four recomputation flag combinations.

Twelve fixed upstream calls cover FP32 and BF16, both with and without
TMA. At each combination they check forward and backward against PyTorch,
delta inference against PyTorch and the cache against the full result.
All passed. To run these in the FBGEMM environment use

```sh
python benchmarks/generative-recommenders/repros/upstream_cases.py attention
python benchmarks/generative-recommenders/repros/upstream_cases.py preprocess-tma
```

**Upstream TMA row strides.** The preprocessing API splits U, V, Q and K
from one packed projection. Upstream constructs TMA descriptors with
row strides of 64, 64 and 32 for a two-head case with dimensions 32 and
16. The actual stride for each view is 192. The unmodified TMA forward
has relative L2 error 2.202 against FP64 on these views, and 1.86e-7
on their contiguous copies. The fork supplies the actual row stride and
the span of the heads for each view, in full and cached attention. Both
layouts then give 1.86e-7. The paired TMA case uses contiguous inputs.
This is a caller-side forward issue. The descriptor reproducer below
imports the unmodified reference directly. The `preprocess-tma` test
above selects the TMA dispatch for the real packed caller and exercises
all four combinations of recomputing UVQK and the normalized input.
All four passed the upstream PyTorch forward and gradient assertions.

**Upstream diagonal overlap.** For 128 rows with 48 history items and
80 targets, a window of 11 exposes a forward indexing error. On the
32 × 64 schedule the history sweep starts at 37. Its single tile
covers [37, 101) and the diagonal sweep starts at 96. Rows 96 through
100 count 13 visible keys instead of 12. With 32 × 32 tiles all counts
are correct. The standalone test uses TMA to run both fixed tiles in
the original checkout. The pointer path has the same issue, including
in the dormant persistent definition. The fork aligns the start of
the separate history sweep down to a key-tile boundary so it ends
before the diagonal. Existing attention masks exclude the additional
early keys. The unfounded divisibility hint on a tile offset was removed.
Both tests below return a nonzero exit on the reference.

```sh
p=benchmarks/generative-recommenders/repros
python "$p/attention_stride.py" ref
python "$p/attention_stride.py" vtc
python "$p/attention_target.py" ref
python "$p/attention_target.py" vtc
```

With the paired 129-row final sequence, 84 targets and a window of
11, the frozen pointer port has a 0.0161 relative L2 error at 32 × 64
and 1.54e-7 at 16 × 32, 32 × 128 and 64 × 64. The fork gives 1.54e-7
at all four shapes. The paired `context-window` case uses 17 keys,
keeping the sweeps separate for all upstream tile shapes. Both arms
then give 1.59e-7 at these four shapes. The fork regression still
exercises the exact 11-key counterexample. No tuning candidate was
removed. The TLX-specific interval helper (19) has similar arithmetic
and requires a separate check on supported hardware.

**Caller interactions.** The original backward returned inference
tensors. When Q, K and V are one leaf, PyTorch may accumulate the three
gradients in place, which inference tensors forbid. The fork uses
`torch.no_grad` and keeps aliased active arguments disjoint on replay.
It also permits the installed TMA allocator to serve Triton requests
aligned to 16 bytes, including persistent reverse scratch, alongside
its original 128-byte descriptor allocations. Seven fork tests passed.
These include two backward calls with a seed sharing Q/K/V storage,
an empty batch, strided inputs, packed gradient destinations, TMA cache updates,
and the wide key tile.

**Long sequences.** The two upstream long-sequence tests request 64
sequences and four heads, with comparison disabled. At that size the
BF16 Q, K, V, output and seed alone need more than 10 GiB. Widening
Q/K/V and their three shadows in the current caller needs more than
24 GiB in addition. Both full upstream methods passed using
[managed memory](README.md#storage-tests-above-device-capacity), with
peak allocations of 42.03 GiB. Each covered all four combinations of
multiple targets and windowing. These exercise the full forward and
backward without a numerical oracle.

For numerical validation we used one sequence and one head with the
same 32,768 history tokens, 32 targets, width 128 and BF16 inputs. An
independent FP64 oracle processes 256 queries at a time against all
32,800 keys and values, accumulating gradients with PyTorch autograd.
Every output and gradient element was included. The largest relative L2
error was 0.00236 for full causal history and 0.00235 with TMA and a
window of 127. Relative infinity norm errors were below 0.004. Both
runs checked the inputs and seed for mutation. Each used under 0.67 GiB
of peak allocated PyTorch memory. A way to request wider shadows with
narrow inputs would help the full-batch caller.

```sh
python benchmarks/generative-recommenders/repros/long_attention.py
python benchmarks/generative-recommenders/repros/long_attention.py --tma --window 127
```

**Training after cache inference.** At seed 42 the upstream STU file
failed in `test_triton` only when run after `test_cached_forward`.
The cache test leaves TF32 enabled. With the same inputs and TF32 off,
both checkouts passed a fixed STU forward and input-gradient comparison.
With TF32 on, in both checkouts 1,973 of 2,000 outputs failed the FP32
comparison before backward. The maximum absolute difference was
0.00198245. The reference uses the [Triton 3.9 ports](compat/).
The fork restores both cuDNN and matmul precision flags in test cleanup.
The flags inside the cache test and the original tolerances are unchanged.
All three tests passed together with 20 cached, one target-invariance
and 100 training examples. To reproduce in the FBGEMM environment run
the two commands below. Both exit nonzero after testing both settings.

```sh
python benchmarks/generative-recommenders/repros/stu_precision.py ref
python benchmarks/generative-recommenders/repros/stu_precision.py vtc
```

**Control flow and temporary memory.** On the real primal an unbounded
ragged loop failed with `'memref.alloc' op Triton tape exceeds the scratch
offset range`. Bounding the loop and guarding its body compiled but kept
1,064,960 bytes of K/V tiles per program in the 128-wide probe. The
masked version compiled with zero global scratch. The reduced example
below isolates the same failure with a runtime bound and a branch.
A runtime bound alone succeeds in this smaller example. Proving that
immutable K/V tiles can be reloaded through a branch would help here.

```sh
p=benchmarks/generative-recommenders/repros/attention_replay.py
python "$p" dynamic-guard  # expected scratch offset error
python "$p" dynamic        # zero bytes per program
python "$p" guard          # 262,144 bytes per program
python "$p" mask           # zero bytes per program
```

**23** has no host call in the reference. A direct launch probe validated
the reverse of the persistent definition on three query waves. Both
paired cases passed. The generated reverse used 53,312 and 108,624
scratch bytes per program for the plain and context-window cases.
The host harness limits the grid to the smaller of the SM count and
half the number of tiles rounded up. The fork specializes the number
of waves for reverse, retains the original descending traversal and
guards inactive programs in the last wave. The regression covers
350 tiles on 170 programs with a 10-program final wave in both
directions. Reducing storage across this outer loop remains an
optimization opportunity. Its reference is the original nonpersistent
attention backward. This experiment measures the same derivative on a
grid outside current upstream training dispatch.

### Fused normalization, gating and dropout

The paired runner sets a fixed 64-bit seed and constructs independent
CPU Philox4x32-10 masks with the same counter layout. FP64 autograd
differentiates the masked expression with each mask fixed. In the
`replay` configuration an HSTU projection would need Y again during
backward. Both Y values are checked. For VTC this is an ordinary active
output with a private seed because reverse consumes it. All other calls
pass just the seed. Affine gradients follow the normalization precision
policy above. Where storage and specialization match, the saved outputs
are the existing FP32 mean and reciprocal standard deviation, or just
the latter for RMSNorm. Other calls recompute these quantities and
disable the corresponding stores. The public output tuples are unchanged.

* **29** uses a separate `_generate_random_mask` forward launch and reads
  the existing packed mask in backward. Both workers select this portable
  implementation by overriding its datacenter Blackwell dispatch predicate.
  The fork uses the original autotuned block size when the forward tuning
  key is present. It omits an empty RMS bias during combined replay because
  a null storage interval prevents VTC from proving output disjointness.
  The block-pointer port masks the logical width of each concatenated
  segment separately. A check against the whole output width permits
  padding lanes of one store to overlap a later segment in the original.
  Paired cases use D=128. Fork tests also cover D=93, strided rows, BF16
  and output reuse. Six paired FP32 cases passed.
* **30** draws random values inside the same single-row primal. The
  `fast` case uses three Philox lanes per counter. Other training cases
  use the first lane with distinct offsets. The fork tests include an
  expanded scalar seed. Eight paired FP32 cases passed. IDs 29 and 30
  replace a partial-gradient kernel and a parameter reduction. Both
  compare the complete backward.

**Upstream HSTU activation discrepancy.** The projection wrapper dropped
`mul_u_activation_type` when calling the ordinary normalization forward
yet passed it to backward. With an identity projection and SiLU requested,
the reference matched the raw-gate output to 7.0e-8 relative L2 while the
gradients matched SiLU to 9.4e-8. Its SiLU output error was 0.935. The
fork forwards the missing argument. Its output and both input gradients
match the requested SiLU math within 1.1e-7. The paired benchmark calls
the normalization primitive directly on both sides. Reproduce the
caller issue with the following commands.

```sh
p=benchmarks/generative-recommenders/repros/hstu_activation.py
python "$p" ref
python "$p" vtc
```


**34** reuses the original per-head group and feature masks. The group
kernel uses one native reciprocal square root in place of a rounded
square root followed by a reciprocal. This also matches PyTorch's use
of a single reciprocal square root. In the seeded BF16 GroupNorm
projection, moving across one rounding midpoint changed the gradient
of weight [241, 67] by 1.1563e-5 on the frozen side. Its gradient
was actually closer to FP64 for that element. After the change, 33 of
512,000 BF16 activations differed from PyTorch instead of 48 and the
weight gradient passed the original check. All 48 GroupNorm flag combinations in
the upstream test body and all five paired cases passed. The
generated gradients reached 3.50e-7 maximum relative L2 in these pairs.

**Remaining upstream BF16 assertion for 30.** The high-level
`HSTUComputeTest.test_compute_output` still fails on the BF16 sigmoid
projection with both PyTorch versions in the README. An exhaustive run
of the 48 non-group parameter combinations from that test passed 40.
The eight BF16 sigmoid cases failed on the forward before invoking VTC.
The standalone script feeds both original and fork primitives the
requested sigmoid explicitly, so the omitted wrapper argument above
does not affect this observation. It reproduces identical differences
in both arms. The 1000 × 512 gated activations differ from PyTorch in
22 BF16 roundings. After projection, one to three of 128,000 elements
exceed PyTorch's original tolerance. With neither concatenation, relative
L2 vs FP64 is 0.0020181 for PyTorch and 0.0020180 for Triton. At [775,
446] FP64 gives 0.05139160158, which is just above the midpoint between
the two BF16 values. Even rounding the FP64 activation directly to BF16
before projection misses the PyTorch comparison. We retain the upstream
primal arithmetic and the failing assertion. This is a numerical
difference outside the direct kernel comparison.

To check what the failing forward assertion hides, the independent
sigmoid probe evaluates all six gradients for all eight configurations.
Both PyTorch and the fork passed the FP64 checks, at most 0.00265
relative L2 and 0.00558 relative infinity norm. In a direct elementwise
comparison of the two weight gradients, three entries per case were
outside the upstream threshold. The other five gradients passed.
When given the same BF16 gated activation, PyTorch addmm with autograd
and the fork passed the original elementwise comparisons for both the
forward and the weight gradient. The tests below retain the original
assertion and check the gradients independently.

```sh
p=benchmarks/generative-recommenders/repros
python "$p/sigmoid_gradients.py"
python "$p/upstream_cases.py" projection  # expected 88 passes and 8 failures
for arm in ref vtc; do
  python "$p/projection_precision.py" "$arm"
  python "$p/sigmoid_projection.py" "$arm"
done
cd generative-recommenders-vtc
tests=generative_recommenders/ops/tests
python -m pytest -q --hypothesis-seed=42 "$tests/vtc_dropout_test.py" "$tests/fake_signature_test.py"
python -m pytest -q --hypothesis-seed=42 "$tests/hstu_compute_test.py::HSTUComputeTest::test_compute_output"
```

**37** differentiates the checked-in Helion-generated Triton source.
The one-warp forward retains `libdevice.rsqrt`, fast division for the
passive dropout scale and both Philox counter conventions. The fork
checks the public autograd wrapper and low-level API with padded seeds.
All five paired cases, including reconstruction of Y, passed. There is
no direct upstream unit test for this definition.

### FP8 side outputs and training precision

**9, supplementary scale VJP.** Upstream uses both outputs as passive
quantization metadata. For a separate correctness check the fork exposes
`triton_quantize_fp8_per_row_with_scale_grad`. It preserves the existing
launcher and training semantics. Only the continuous scale receives a
seed. The VTC reverse uses the same primal with the unused E4M3 cast
and store specialized out. No straight-through gradient is assigned to
the codes. Independent FP64 autograd differentiates the row-wise
absolute maximum, clamped at 1e-12 and divided by 448. All three FP32
cases passed including clipped rows, tied extrema and a transposed
513-column input. Maximum relative L2 was 1.27e-7 or less. Fork tests
also cover padded rows, an empty batch, BF16, FP16 and strided seeds.
The reference uses the input pitch to store compact codes. A padded
input can therefore write past the end. The fork uses the output pitch.
We restrict shared comparisons to the safe layouts.

With seed 42 the scale and its gradients also passed all three cases in
BF16 and FP16. The strict passive code comparison in `default` and
`transposed` flagged 3 and 29 BF16 bytes, and 1 and 4 FP16 bytes in
each checkout. For example, −42 rounds through −42.000004 to −44
instead of −40. Staging FP32 reciprocal and multiplication on the CPU
predicted all 44,412 codes in those four cases. The same procedure for
11 below accounts for 83,394 codes total per checkout.

```sh
python run-benchmark.py generative-recommenders --op fp8-row-scale --config all --check-only
```

**10 and 11.** The training contract sends a cotangent to the
full-precision normalized or gated value. It treats row-wise FP8 codes
and scales as passive. The worker checks those codes exactly against
CPU E4M3FN conversion and checks scales separately. VTC receives the
same full-precision primal with quantization and statistic stores
disabled at specialization time. Both primal ports explicitly zero
masked affine loads because the scale reduction sees padding. Reverse
recomputes statistics from the original inputs. No FP8 result is used
as a stand-in for an activation. Nine paired configurations passed,
including tail features, weight-only activity and reconstructed Y.
The HSTU case stops before the projection matrix multiply and starts
backward with a nonuniform dY. For paired reconstruction we observe Y
during both calls. A fork test also checks a complete projection that
omits Y in forward and reconstructs it in backward.

* **11, rounding of the side result.** With seed 42 the strict code
  comparison found two different bytes for BF16 `concat`, the same two
  for BF16 `replay` and one for FP16 `x` in each checkout. The real
  quotients land on E4M3FN rounding boundaries at 54, 42 and −50.
  FP32 reciprocal and multiply round to 53.999996, 42.000004 and
  −50.000004 respectively. The encoded values become 52, 44 and −52.
  An independent CPU calculation using the FP64 activation and the
  staged FP32 operations predicted all 38,982 codes per checkout in
  these three cases. The runner retains its strict mathematical
  comparison and exits nonzero on these examples. The active result
  and all gradients passed. Reproduce the byte comparison with
  `fp8_rounding.py` below.
* **Passive FP8 conversion.** Even the library-free square in
  `passive_fp8.py` segfaulted in the Enzyme pass pipeline when an extra
  passive result was cast to E4M3FN. This happens with and without
  `saved_output_args`. The FP32 control passed. The expected result
  is a gradient for the active square with no derivative contribution
  from passive storage. Eliminating the unused conversion before AD
  or supporting the cast is a compiler opportunity.
* **10, upstream inference stride.** With `save_y=False`, the original
  launcher passes the input pitch when the FP8 result has compact
  rows. On a 4 × 7 input with pitch 10 a guarded buffer showed seven
  unwritten entries and seven writes past the logical end. The fork
  passes the actual FP8 output stride. Both counts become zero.
* **11 and 30, upstream dropout counters.** For the FP8 gated forward,
  concatenation uses a power-of-two row width to step between random
  sequences. The shared handwritten backward advances by the logical
  width. The ordinary fast path with just U or just X concatenated also
  selects different lanes in forward and backward. For 43 × 93, the
  independent Philox oracle found 3,753 wrong mask entries in the FP8
  replay and 1,879 or 3,742 in the fast single-sided replays. Reference
  gradient relative L2 errors ranged from 0.68 to 0.88. Differentiation
  of each actual primal yielded zero mask errors and at most 1.52e-7
  relative L2. These three cases stay in the discrepancy reproducer.
  The comparisons with dropout and multiple FP8 segments use width
  64, and fast dropout in the paired runner uses all three segments.

```sh
p=benchmarks/generative-recommenders/repros
# The next two commands crash on the recorded build. Disable core dumps.
ulimit -c 0
python -X faulthandler "$p/passive_fp8.py"
python -X faulthandler "$p/passive_fp8.py" --saved --reduce
python "$p/passive_fp8.py" --saved --reduce --fp32
for arm in ref vtc; do
  python "$p/fp8_stride.py" "$arm"
  python "$p/fp8_rounding.py" "$arm"
  python "$p/dropout_counters.py" "$arm"
done
```

### FP8 matrix multiplication

**12** is counted separately as a training surrogate. The public
operator's forward computes a quantized matrix product with row and
column scales and a bias. Its handwritten backward uses two *unquantized*
matrices that the Triton launch never sees. AD of that quantized launch
alone cannot reproduce this contract. The fork specializes the same
persistent definition with absent scales for replay. It uses the original
training matrices, IEEE dot products, FP32 shadows and one final cast.
The launcher retains the input bias alongside the original matrices.
There are no extra intermediate tensors saved by the user. The original
FP8 path and all five forward tuning choices are preserved. Static
tile and reduction loop bounds in replay permit allocation of compiler
scratch. A 897 × 833 × 65 check spanning more than one grid wave used
98,336 scratch bytes per program and matched FP64 autograd to better
than 1.7e-7 relative L2. Replaying loop invariants is a possible memory
optimization.

The benchmark passes prepacked inputs to both arms. Its CPU FP64
forward oracle uses the actual packed values and scales. Its independent
backward oracle differentiates the unquantized expression. The CLI
and JSON carry the `full-precision-surrogate` contract. Compare the
whole backward, including the reference sum and both matrix products.

```sh
python run-benchmark.py generative-recommenders --op fp8-addmm-surrogate --config all --check-only
```

**9 and 12, upstream strides.** The standalone FP8 quantizer has
the same padded-row bug as 10. On the guarded example it also left
seven entries unwritten and touched seven beyond the logical result.
The fork gives the kernel a separate output stride. There is no
standalone derivative for quantization. With a vector bias sliced
from consecutive even and odd values, 12 ignored its stride and
changed the output by up to 47. The fork passes the last bias stride
for both bias ranks and uses it for the vector load. The paired cases
use contiguous vectors. The `fp8_stride.py` reproducer above covers
all three wrappers.

### Full HSTU output projection

The outer projection is a composition of kernels. Its standalone
measurements remain at the boundaries of 1, 12, 29, 30 and 34. The
fork also replaces both matrix multiplies and the residual gradient in
the HSTU output backward. This adds no definitions to the count. The
existing forward can select PyTorch addmm on AMD or datacenter Blackwell.
The tested GPU selects the ordinary Triton forward.

* With a saved activation Y the generated matrix reverse returns all
  three gradients. With recomputation enabled, normalization must first
  receive the cotangent for Y. At fixed W, the function Y @ W + X is
  affine in Y and X. Their reverse can use zero Y and zero X without
  saving either. W is passive in that call. The existing normalization
  reverse returns Y as it computes its own gradients. A second projection
  reverse activates W alone at the real Y. Only active shadows are
  initialized. Both schedules have tests that reject a Python
  `torch.mm` call during backward.
* **1, precision of the seed for a fused gate.** Two 64-column partial
  sums of widened BF16 values selected different rounding bins from a
  single 128-column reduction at 73 of 1,536,000 entries. For the
  GroupNorm case at row 972 and feature 265, the exact cotangent was
  −0.00235748454. The two-part value rounded to −0.00234985352. The
  one-part value and PyTorch rounded to −0.00236511230. Cancellation at
  the gate caused one entry of dU to miss the upstream tolerance. A
  tensor-core replay of the widened values changed another entry in a
  SiLU projection. The fork uses an IEEE FP32 128-column reduction
  for these wider BF16 projections. Both cases then had zero different
  cotangent codes from PyTorch on SM120. All 48 GroupNorm calls
  and 40 non-group calls passed. The remaining eight non-group calls
  stop in the sigmoid forward described above. The original test
  tolerances are unchanged.

```sh
python benchmarks/generative-recommenders/repros/projection_seed.py
```

For 12 the caller uses the same full-precision surrogate and activity
split as the standalone training operator. Both projection schedules
passed with nonuniform cotangents, zero and repeated gradients, including
a real prepacked FP8 forward. The runner keeps the two FP8 contracts
separate. In particular, timing `fp8-hstu-output` excludes these outer
matrix launches.

### Additional primal without a reference derivative

**88** is the non-TLX fused SwiGLU. It has a callable launcher but no
training wrapper, handwritten pullback or upstream test. The fork keeps
the exact original JIT implementation and autotuned forward. A JIT
wrapper supplies static K and compact weight strides for the generated
reverse. The three gradients accumulate in FP32 and only requested inputs
receive shadows. This adds one supplementary AD result outside the
replacement count. In `swiglu` the frozen worker checks the primal alone.
The VTC worker checks the primal and each active gradient against
independent FP64 autograd. All four cases passed with relative L2
at most 2.55e-7 and zero compiler scratch on the generated launches.
Fork tests include BF16 and FP16. No handwritten timing exists.
The unrelated TLX path in 87 cannot run on this stack.

```sh
python run-benchmark.py generative-recommenders --op swiglu --config all --check-only
```
