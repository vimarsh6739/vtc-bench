# NeMo Speech kernel inventory

The frozen [Speech revision](https://github.com/NVIDIA-NeMo/Speech/tree/f7475d248b74d24d84f6304e2ae7d839e979d884)
has **39 distinct launchable Triton kernels**. Of these, **10 training primals**
have handwritten derivatives, 15 more kernels implement their backward paths,
13 are auxiliary or inference kernels, and one is test-only. No handwritten
JVP or joint primal/JVP kernel was found. A merged autograd function can call
several kernels. The unit counted here is a Triton definition.

I searched all 2,712 tracked files for Triton imports, decorators, language
operations, generated code and launches, then inspected call sites. There
are 77 JIT definitions at 77 source locations, including 32 inlined helpers
and 45 entries. Six entries are repeated verbatim in both EasyMagpie trees.
The two files have identical bytes. Counting those copies once gives 39
entries (38 in production) or 71 definitions including helpers. Different
tilings, branches, data types and length masks do not increase these counts.

## Coverage at the published pins

All **10 of 10** training primals have validated VTC reverses. No
eligible kernel is blocked. The seven direct comparisons are the
standalone KL, log probabilities, lattice loss, CTC, fused subsampling
and the atomic schedules of both vocabulary projections. Depthwise,
packed depthwise and packed attention have multi-kernel handwritten
backwards. Both chunked projection schedules include GEMMs as well.
The [runner](README.md) reports phase ratios for these larger comparisons.

The [upstream test selection](UPSTREAM.md) passed **766 tests** on the
[original integration](https://github.com/vimarsh6739/Speech/commit/57ec2135bcf594927696050ad2f0bc85b17d480f). This includes 732 existing cases and 34 new regressions.
One existing CTC case uses the FP64 gradient oracle explained below.
The [updated caller](https://github.com/vimarsh6739/Speech/commit/decfc152f0c58c33db817fb6030367cf365ed99c)
with [dev38](#dev38-validation) passed the same selection, with the same skip.
The counts below are disjoint. Earlier counts in the per-operator notes refer to
overlapping test runs during integration.

| Tests | Passed | Skipped |
| --- | ---: | ---: |
| CTC, fast subsampling, packed depthwise, k2 and Turbo including model tests | 718 | 0 |
| Packed relative-position kernel and dispatch | 32 | 1 |
| Packed Conformer FP32, BF16, dropout and convolution dispatch | 4 | 0 |
| Fixed-tile production projections | 12 | 0 |

The 64 GiB attention fixture was the only skip. Both arms passed an
additional large-stride offset probe on 32 GiB cards, described below.
The full 64 GiB stress case is still unverified.

The [fresh-clone results](VALIDATION.md) give per-configuration errors,
thresholds, launch counts, version pins and smoke timings. **All 53
original cases passed in both arms.** VTC also passed the two independent
diagnostics where the frozen gradient failed. The runner checks the
generated reverse name and count, and an inventory test verifies that
exactly the 15 standalone backward definitions have been removed.

The dev35 follow-up adds four [larger vocabulary cases](README.md#larger-rnn-t-grids),
a 128-lane CTC case and the [long FP32 lattice diagnostic](#rnn-t-lattice). Both arms passed
all 58 standard comparisons. The three reference diagnostics stay
outside the timing set.

The [dev38 report](performance.md#dev38-results) separates the compiler
changes from the two caller edits. Both callers pass all 58 comparisons
with this compiler at seed 42. The [TF32 check](#tf32-relu-boundary)
at seed 2027 has one shared numerical failure.

## Optimization progress

Before changing the compiler, two warmed dev35 runs at
[the merge](https://github.com/vimarsh6739/vtc-bench/commit/6600cecf243f8f0c46b377796da15d21f9121a57)
passed all 53 original paired checks on an RTX 5090. The geometric mean
of the per-case median VTC / NeMo kernel ratios was **1.628×** over
30 single-kernel backward cases. Eight were below 1. The other 23 cases
measure phases. The [expanded control](https://github.com/vimarsh6739/vtc-bench/commit/b6c03130609304fa4e8e1b12b14a9189efdc15fe)
keeps that caller revision and adds five larger configurations and a
profiler boundary check.

The next two caller changes use dev35's existing `vtc.stop_gradient`.
[Standalone KL](https://github.com/vimarsh6739/Speech/commit/7b79b5b139180f9bdaa43661815f6403c65f19c3)
now normalizes each row once. [Paired projection](https://github.com/vimarsh6739/Speech/commit/decfc152f0c58c33db817fb6030367cf365ed99c)
uses the already projected logits for each detached target. All 16
affected comparisons passed on the unchanged dev35 wheel. The three
upstream files covering KL, log probabilities and paired projection
passed 124 tests with the development compiler. Keep these caller effects
separate when attributing compiler speedups.

### Isolated compiler experiments

The following exploratory measurements used seed 42, an RTX 5090 and
the same NeMo caller on each side of a change. The table gives VTC
times in microseconds. These experiments help identify bottlenecks.
They use separate development builds and do not add up to a release
speedup.

| Operation | Scope | Before | After | Compiler change |
| --- | --- | ---: | ---: | --- |
| RNN-T loss, FP64 | Backward kernel | 5349.3 | 610.5 | Invert a cyclic gather with one gather |
| CTC, large BF16 | Backward kernel | 1568.0 | 188.8 | Sum only the shared prefix at the clamped boundary |
| KL, large BF16 | Backward kernel | 198.7 | 73.6 | Bound grid axes by already keyed strides to prove disjoint updates |
| Projection, chunked FP32 | Backward phase | 418.8 | 354.4 | Skip the cancelling maximum adjoint in a local log-sum-exp |
| Paired projection, production | Backward phase | 584.9 | 555.3 | Match independent mass and maximum pairs in the same loop |

Applying the two caller changes to their respective development
builds then took large BF16 KL from 73.6 to 48.4 µs and paired production
projection from 555.3 to 459.2 µs. These last two comparisons change the
primal program presented to the compiler.

The development compiler passed all 124 Triton lit tests through
the nested-cache fix. The previous compiler failed the four-warp
barrier probe, the two-tile saved reduction and the bounded recurrence
with two early exits. Focused GPU tests now pass all three. In a separate
CTC trial, marking the actual 1,027-class loss as a saved output passed
the FP64 check. On the final dev36 build, the four standard cases and
the wide diagnostic generated identical reverse instructions with and
without the saved loss. The caller keeps its existing seed-only launch.

### Hardware evidence from the original compiler

The [counter probe](README.md#device-counters) checked 18 matched cases
at the [dev35 control](https://github.com/vimarsh6739/vtc-bench/commit/41c847d4b24e61754559364c92bc2f2901665b5c).
All passed FP64 and the 24 handwritten and 21 generated Triton
launches matched their expected names, grids and block sizes. Results
below use a single warmed backward. Sector counts add the load and
store counters for local memory, or global reduction and atomic sectors
for the last row. These are measurements of work performed, independent
of the static counts of spills and atomic instructions.

| Case | Counter | NeMo | Dev35 |
| --- | --- | ---: | ---: |
| RNN-T loss FP64 | Warp instructions | 465,283 | 5,921,268 |
| CTC large BF16 | Warp instructions | 475,860 | 8,978,687 |
| Chunked projection FP32 | Local sectors | 304,416 | 1,073,216 |
| Paired chunked projection FP32 | Local sectors | 160,848 | 3,613,636 |
| KL large BF16 | Global atomic and reduction sectors | 0 | 5,249,300 |

### Dev36 validation

See the [compiler measurements](performance.md) for the
compiler-only comparison and the two caller changes. The updated
[compiler](https://github.com/EnzymeAD/Enzyme-JAX/compare/315893296f94e125e106e6e510394e4035d81911...7cc764483a116697d32f2929021ee162d76a6cbe)
and [VTC](https://github.com/EnzymeAD/vtc/commit/498a26431f5272f0a7b63d1fc2cf5882a9b8dd68)
pass all 58 standard pairs at seed 42. VTC also passes all three
diagnostics. The frozen failures remain separate from timings.

Re-run these checks from the benchmark root with the pinned dev36 build.

| Area | Script and arguments in `benchmarks/nemo/repro/` | Result on RTX 5090 |
| --- | --- | --- |
| Reverse barriers | `barrier.py` | Correct inverse rotation in all five trials each at one and four warps |
| Nested pointer analysis | `saved_reduction.py` | Both one and two class blocks pass |
| Loop lowering | `loop.py bounded` and `loop.py exits` | Both pass. The second used to leave a dead branch cache |
| Large offsets | `large_offsets.py vtc` | Maximum relative L2 2.42e-7 with the last head at 65,600 or 2,147,483,712 elements |
| Lattice cancellation | `lattice_accuracy.py vtc` | FP32 target mass error 3.33e-7. Replace `vtc` with `ref` for the frozen failure |
| Packed CTC | `ctc_accuracy.py vtc` | All entries within the original upstream tolerance against FP64 |

### FP32 projection scheduling

The single-chunk FP32 tests are complete backward phases. The Triton
launcher computes row gradients, then NeMo runs separate matrix
multiplications. Use `python benchmarks/nemo/repro/chunk_resources.py`
for the first tile and `python run-benchmark.py nemo --op rnnt-joint --config chunked --check-only`
for the second one. The first probe now prints the actual reverse
launch and numerical errors when compilation succeeds.

* On dev36 the second tile expands one 128 × 64 by 64 × 128 IEEE
  FP32 dot into 8,192 multiply-adds per thread at four warps. The
  compiled kernel reports 4,464 spills and a 17,856-byte stack per
  thread. In an offline experiment, supplying a safe grid bound
  allowed a direct store in place of the atomic. The stack still
  required 17,560 bytes.
* The dev37 compiler loads 16 consecutive contraction coordinates
  per iteration and carries the FP32 accumulator. It can share the
  weight load across both projections. It preserves tile selection,
  predicates, input precision and the caller's scratch allocation.
  On the original second tile the spill count fell to 274. The
  corresponding paired projection went from 1,580 to 28.
* The first tile needed 114,688 shared bytes on dev36. With the
  tiled contraction it used 57,344 and passed the FP64 oracle. All four
  chunked comparisons passed. Two masked projections with NaN
  padding and a prefilled gradient matched FP64 autograd exactly.

The scheduling trial below starts with the dev36 wheel and the updated
caller. It varies only the dot rewrite. Each entry combines two warmed
runs, with the four trials ordered control, candidate, candidate,
control. All four cases gave identical error metrics. The GPU was
shared. These are isolated development measurements.

| Backward phase in µs | Dev36 | With tiled dot |
| --- | ---: | ---: |
| `rnnt-joint/chunked` | 353.67 | 57.28 |
| `rnnt-joint/chunks` | 1,056.17 | 170.02 |
| `rnnt-joint-kl/chunked` | 242.84 | 79.62 |
| `rnnt-joint-kl/chunks` | 694.86 | 208.79 |

### Recurrence and normalization experiments

* In the RNN-T loss loop, reverse needs the two exponentials already
  computed by the stable log-add-exp and a flag for two absent paths.
  The compiler replaces two private input slots with the exponential
  results, keeping the same allocation and memory traffic. It stores
  negative infinity in slot one when both inputs are absent. In that
  case both exponentials have identical inputs, so slot two suffices
  to recover both. No user-managed state is added.
* The differentiated loop went from six exponentials in TTIR to two.
  Two runs per build in the same order as above gave backward kernel
  times of 8.11 → 5.81 µs in FP32 and 570.05 → 408.66 µs in FP64.
  The candidate took 0.716–0.765× dev36 time on the five standard cases.
  FP64 autograd checks also passed the long FP32 diagnostic on VTC.
* In standalone symmetric KL, both normalizers project a scaled
  difference of probability rows. The two row sums are zero in real
  arithmetic when the scale is uniform over the support of both rows.
  Removing the corrections in a compiler trial takes the reduction
  count from six to four and the BF16 register count from 102 to 72.
  Guard the simplification by checking the normalization axis, uniform
  scale and the support of both rows. A partial-row objective still
  needs the two corrections.

For the symmetric KL trial, all six configurations passed FP64 checks.
The asymmetric case passed with its original expression. The following
measurements use the same shared-device protocol as the dot trial.

| Backward kernel in µs | Dev36 | Without the zero-sum corrections |
| --- | ---: | ---: |
| `rnnt-kl/large-bf16` | 47.98 | 31.62 |
| `rnnt-kl/large-fp32` | 104.02 | 100.45 |
| `rnnt-kl/fp64` | 79.52 | 73.55 |

The larger of the two FP32 gradient errors moved from 3.04e-7 to
3.18e-7 in relative L2. The limit remains 3e-6.
Two additional CUDA tests exercise large shifts, equal maxima,
masked tails, a zero seed and the partial objective. The partial objective
retains all six reductions.

The production projection has a separate opportunity. Its backward
loop reads a matrix of shifted logits only to exponentiate it again.
Storing the strict forward exponential in the same private slot
reduced PTX exponential instructions from 274 to 146 and spills from
302 to 252. In two trials per build the complete backward took
534.41 → 477.88 µs, including the GEMMs. Error metrics were unchanged.

### Early exits and seed copies

In the selected log-probability backward, the inactive branch returns
a constant. Both branches clear the incoming gradient, so VTC normally
copies it to protect the caller. The optimization checks that an entry
branch cannot repeat, both arms use the same address and mask, and the
read addresses are disjoint across the entire launch. An FP64 seed can
also be borrowed when it is disjoint, independently of the rules for
gradient atomics. With this proof the BF16 trace lost one copy and
kept one fill for the input gradient. Inspect `rnnt-logprobs/bf16` with
[the event report](README.md#comparing-repeated-runs).

### Dev37 validation

[VTC dev37](https://github.com/EnzymeAD/vtc/commit/0e13ac10b79108c648287d45ae2a04287b9d89d5)
uses the [separately versioned build](https://github.com/EnzymeAD/Enzyme-JAX/commit/cf3101657ea41aff8ea93e99031df5e881310991)
of [five Enzyme-JAX changes](https://github.com/EnzymeAD/Enzyme-JAX/compare/7cc764483a116697d32f2929021ee162d76a6cbe...4c1f0a0b06546a41a5250cda1274b3c054bb27c5).
Both the previous and the updated callers passed **58/58** paired
comparisons at seed 42. VTC passed the three reference diagnostics.
The independent large-offset probe again reached a maximum relative
L2 error of 2.42e-7. The updated callers also pass all 58 cases on
the repository's standard dev35 stack.

All 129 Triton compiler tests and 154 VTC raw-launch tests passed.
The full VTC suite passed all 187 tests in both editable and wheel
installations. The 14 single-kernel JVP comparisons passed their FP64
checks on both arms. Recompiling 77 archived FLA inputs from 38
definitions with the dev37 fast-math pipeline changed four optimized
TTIR programs and zero native executable sections relative to dev35.

On the updated caller, 27 of the 58 generated backward paths changed
between dev36 and dev37. All 137 handwritten launch sites and all 58
generated forward paths had the same launch geometry and executable
code. Compare the [timing controls](performance.md#controls) before
attributing an improvement to the compiler.

### Masked attention

The previous attention transformation matched a value dot with
narrowed probabilities in forward mode. NeMo replays this dot in
FP32 and substitutes a denominator of one on inactive query rows.
The common maximum cancels only if those rows cannot expose the
unnormalized result. Check both output masks, including the log
normalizer. An unmasked log normalizer can expose the maximum, in
which case the derivative must remain.

In a trial on dev37 the matched ragged backward used 16,896 bytes of
scratch per program, down from 50,688. Shared memory went from 83,712
to 65,536 bytes and spills from 432 to 280. A shared-device comparison
with two runs per build measured 538.28 → 413.32 µs for the ragged
backward phase, 234.64 → 198.21 µs for BF16 and 232.47 → 197.75 µs
for FP16. All four NeMo configurations passed FP64 checks.

For the 13-frame FP32 case the trial made a 64 × 64 tile fit the
device. The fallback ladder then did more masked work. Spills went
from 30 to 240 and the backward phase took 54.35 µs instead of
42.42 µs. The final change preserves the earlier code for a provably
partial FP32 tile. All four cases match the intended builds in both
FP64 error measurements and native instructions. The short case
matches dev37 and the other three match the trial. Run
`python run-benchmark.py nemo --op rel-pos --config all --phase both`
and compare the event traces as well as phase times.

### Dev38 validation

[VTC dev38](https://github.com/EnzymeAD/vtc/commit/63577cc67a7226302efb44e7ead15c5ba1355f87)
enables the [attention proof](https://github.com/EnzymeAD/Enzyme-JAX/commit/8541ed3ef74204fa9d8e2dc60545b91bc6394310)
for fast reverse mode. The [wheel commit](https://github.com/EnzymeAD/Enzyme-JAX/commit/906afc7f36e85f09b6d308b59cc4c7dc35cfbea2)
changes only the version. Five CUDA regressions check both cotangents,
repeated accumulation and the case where the log normalizer is
unmasked. Across all 58 configurations only the three intended
attention backward kernels changed native instructions from dev37.

Both arms passed all 58 checks at seeds 42 and 123 on the updated
caller. VTC passed all three frozen-reference diagnostics at seed 42.
The two early exits, shared barrier, saved reduction and first FP32
projection tile probes pass. Only the deliberately unbounded loop
still fails to lower in these compiler probes. For the large-offset
check the maximum relative L2 error was 2.42e-7 both below and above
2³¹ position elements.

The 130 Triton compiler tests and 159 raw-launch tests passed. All 192
VTC tests passed in both the editable and wheel installations with no
CUDA skips. The 14 JVP cases and 111 Liger cases passed FP64 checks
on both arms. The [ASR suite](UPSTREAM.md) passed 766 tests, including
the 21 checks on a non-current GPU. Only the test requiring 64 GiB
of device memory skipped.

See [validation details](performance.md#accuracy-and-regressions)
and the [counter measurements](performance.md#remaining-bottlenecks)
for the regression suites and the work still executed by these kernels.

## Compiler follow-up

| Area | Affected kernels | Evidence and next investigation |
| --- | --- | --- |
| Loop lowering | RNN-T lattice, CTC, attention | [Loop probe](repro/loop.py) with `unbounded` still needs a bound on tape length. Reduce the gap between shape-derived scratch bounds and actual lengths. |
| Replay and storage | CTC and vocabulary projection | The optional saved outputs now compile. Reusing only the final loss or log normalizer leaves intermediate recurrence storage intact. Investigate storing less of the recurrence and replaying only cheap terms. |
| Dynamic specialization | Both vocabulary projections | [Grid probe](repro/dynamic_grid.py) still compiles three variants with a callable grid and a fresh-zero promise. Preserve dynamic shapes while using buffer initialization facts. |
| Resource pressure | Both projections, packed convolution and attention | The [FP32 tile probe](repro/chunk_resources.py) now needs 57,344 shared bytes, down from 114,688. Look at the BF16 production cases next. The plain projection still uses 603,648 bytes of scratch per program. |
| Deterministic reductions | Packed convolution and attention | The caller replicates inputs for overlapping windows or issues ordered reverse launches. Explore fixed-order reductions with lower temporary storage and more parallelism. |
| Numerical accuracy | CTC and RNN-T lattice | Keep the independent FP64 checks and mass identities when optimizing recurrence arithmetic. |

## Ten training primals

Paths below are relative to [nemo/collections/asr/parts](https://github.com/NVIDIA-NeMo/Speech/tree/f7475d248b74d24d84f6304e2ae7d839e979d884/nemo/collections/asr/parts).
Line numbers refer to the frozen files. “One” means one handwritten Triton
reverse launch for one primal. CUDA fills, casts, and PyTorch reductions
are additional work and must be accounted for separately.

| Case | Primal kernel | Handwritten backward | Status and comparison scope |
| --- | --- | --- | --- |
| rnnt-kl | `turbo_transducer/rnnt_consistency_triton.py:24` · `_kl_div_fwd_kernel` | `_kl_div_bwd_kernel` | [Validated](https://github.com/vimarsh6739/Speech/commit/c256b447896c3b8c6c9c1129e8f48104b22eb9e3). One. Symmetric KL detaches the target in each direction. The shared logits buffer already contains a gradient in the composite path. |
| rnnt-logprobs | `turbo_transducer/rnnt_logprobs_triton.py:27` · `_rnnt_logprobs_fwd_kernel` | `_rnnt_logprobs_bwd_kernel` | [Validated](https://github.com/vimarsh6739/Speech/commit/4f0503167eece52a4bc606f6755d9f0874fc5999). One. Target and blank scores have independent seeds. Shifted log-sum-exp is saved. The clamp is an optional training policy. |
| rnnt-loss | `turbo_transducer/rnnt_loss_triton.py:34` · `_rnnt_fwd_kernel` | `_rnnt_bwd_kernel` | [Validated](https://github.com/vimarsh6739/Speech/commit/1e648355116ad30db7aba0071527ef124c8370fc). One diagonal recurrence. The original reads its own alpha table after a barrier. FastEmit reweights only the target gradient. |
| ctc | `triton/ctc_loss.py:227` · `_alpha_kernel` | `_beta_grad_kernel` | [Validated](https://github.com/vimarsh6739/Speech/commit/8dc180793b237020c5a9f98283e4f64ecdc7f0da). One. Dynamic frame count and repeated labels. NeMo exposes a **logit** gradient for a log-probability input. |
| subsampling | `triton/subsampling.py:149` · `_forward_kernel` | `_backward_kernel` | [Validated](https://github.com/vimarsh6739/Speech/commit/0e6b572e320dae08ee89725d0ea89e02b75bee9a). One. Mel input is constant. Four trainable parameters, two packed tap layouts, and a PyTorch merge. |
| depthwise | `triton/depthwise_conv.py:126` · `_forward_kernel` | `_input_grad_kernel`, `_weight_grad_kernel` | [Validated](https://github.com/vimarsh6739/Speech/commit/66663d580a8e16a28d583b103444029c7987e35e). Two launches. Overlapping windows and shared parameter reductions. |
| packed-depthwise | `triton/packed_depthwise_conv.py:80` · `_window_kernel` | Same kernel with `FLIP=True`, then `_filter_grad_kernel` | [Validated](https://github.com/vimarsh6739/Speech/commit/8892d04834e92233ff8275b76e05738446a39ab4). Two launches plus a split reduction. Higher-order gradients reuse the custom ops. Determinism is required. |
| rel-pos | `triton/rel_pos_attention.py:627` · `_forward_kernel` | `_delta_kernel`, `_dkv_kernel`, `_dq_kernel` | [Validated](https://github.com/vimarsh6739/Speech/commit/e8605ba812ee463be8eb9f0f57149b620fca9878). Three launches plus positional GEMMs. Ragged key loop, dropout replay and FP32 position gradient. |
| rnnt-joint | `turbo_transducer/rnnt_joint_fused_vocab_triton.py:137` · `_rnnt_joint_fused_vocab_fwd_triton_kernel` | `_rnnt_joint_fused_vocab_bwd_triton_kernel` or `_rnnt_joint_fused_vocab_bwd_grad_logits_triton_kernel` | [Validated](https://github.com/vimarsh6739/Speech/commit/c9b31ae3a99660fc50930ea44077be682e6285cd). One atomic launch or chunked logits plus GEMMs. Pruning, descriptor and precision modes. |
| rnnt-joint-kl | `turbo_transducer/rnnt_joint_fused_vocab_consistency_triton.py:158` · `_rnnt_joint_fused_vocab_consistency_fwd_triton_kernel` | `_rnnt_joint_fused_vocab_consistency_bwd_triton_kernel` or `_rnnt_joint_fused_vocab_consistency_bwd_grad_logits_triton_kernel` | [Validated](https://github.com/vimarsh6739/Speech/commit/57ec2135bcf594927696050ad2f0bc85b17d480f). Same two schedules with paired teacher and student and detached KL targets. |

`k2/rnnt_logprobs_triton.py` is a compatibility wrapper. The log-probability
plus KL autograd function launches both underlying primals. The loss from
logits composes log-probabilities and the lattice loss. None defines another
primal. Packed convolution uses the same definition in both directions.

## Entries without a handwritten derivative

| Source | Kernel definitions | Reason |
| --- | --- | --- |
| `submodules/ngram_lm/ngram_lm_triton.py` | `ngram_advance_triton_kernel`, `ngram_multi_advance_triton_kernel` | Decoding state traversal and score lookup, no training backward. |
| `triton/packed_dropout.py` | `_pack_mask`, `_unpack_mask` | Boolean and byte mask codec. PyTorch owns both native dropout and its backward. |
| `triton/packed_rotary.py` | `_packed_rotary` | Inference only. `_can_fuse_packed_rope` explicitly excludes grad-enabled calls. |
| `turbo_transducer/rnnt_joint_fused_vocab_triton.py` | `_select_pruning_starts_kernel`, `_copy_pruned_hidden_kernel` | Discrete selection from scores and a gather for the chunked backward. Neither has its own derivative. |
| `tools/easymagpie_vllm_omni_v{1,2}/easymagpie_vllm_omni/codec/kernels.py` | `_packed_half_snake_kernel`, `_gather_packed_state_inputs_kernel`, `_pack_causal_conv_output_kernel`, `_packed_causal_conv1d_kernel`, `_update_packed_state_kernel`, `_packed_causal_deconv1d_kernel` | Serving kernels. Some have differentiable arithmetic but neither version provides a derivative to replace. |
| `tests/collections/asr/test_packed_attention.py:46` | `_keep_mask_kernel` | Test-only reconstruction of a Philox dropout mask. |

## Inlined helpers

These 32 functions have no independent launch. Their arithmetic is included
in the parent kernel when active.

| File stem | Definitions |
| --- | --- |
| ctc_loss | `_logsumexp3`, `_extended_labels`, `_frame_log_probs` |
| depthwise_conv | `_decode_position`, `_load_tap`, `_load_input_at_tap` |
| packed_depthwise_conv | `_window_row`, `_filter_row` |
| packed_rotary | `_rotate` |
| rel_pos_attention | `_load_rows`, `_store_rows`, `_dot`, `_term_offsets`, `_keep` |
| subsampling | `_window_cells`, `_load_params`, `_load_window` |
| rnnt_joint_fused_vocab_triton | `_load_lattice_rows`, `_load_lattice_row_grads`, `_rnnt_grad_logits`, `_get_lattice_offsets` |
| rnnt_joint_fused_vocab_consistency_triton | `_online_exp_sums_update`, `_target_blank_logits`, `_target_blank_logits_matmul`, `_limit_logprobs`, `_paired_grad_logits`, `_has_excluded_rows`, `_load_targets_unmasked` |
| utils_triton | `log_add_exp`, `matmul`, `block_offsets_int64`, `load_rows_block` |

## Integration notes

### RNN-T consistency

The symmetric primal still computes half the product of the difference in
probabilities and the difference in log probabilities, summed over classes.
NeMo's PyTorch contract detaches each KL target. The symmetric path
stops the derivative of the probability difference, retaining both
active log probabilities. This replaces the passive pointer aliases
that repeated both normalizations in the initial pullback. Asymmetric
KL needs only a constant teacher. The shared log-probability path omits
the fresh-zero promise and accumulates into both halves of one buffer.

The consistency tests and `TestRnntLogProbsWithConsistency` passed 51
tests on two RTX 5090s, including FP64 gradcheck, a new nonuniform and
zero-seed check, the memory bound and non-current-device execution.

### RNN-T log probabilities

The primal is unchanged. The reverse takes independent target and blank
seeds and the original shifted log-sum-exp. Masked, padded rows must have
zero gradient even on nonfinite intermediates. Both this and the lattice
use strong zero. The optional training clamp now acts on the final logit
gradient in place, costing an additional PyTorch launch when enabled.
The default timing has no clamp. Tests of the log probabilities, k2
compatibility API and RNN-T loss passed 115 cases including Numba
comparisons with NeMo's CUDA 12 dependency versions.

The standalone helper permits the target and blank to coincide. For that
edge case the original backward overwrites the blank contribution with
the target contribution. An FP32 probe gave +0.1553851 at the selected
logit versus -0.36336353 from FP64 autograd and -0.36336350 from VTC.
The difference equals the missing blank seed. Normal RNN-T training and
the runner use nonblank labels. To reproduce, run the fork regression
`test_rnnt_logprobs.py::TestRnntLogProbs::test_both_scores_select_the_same_class`
against each checkout. It compares to PyTorch and fails on the frozen
code. This is a caller-visible reference discrepancy.

### RNN-T lattice

The original alpha recurrence uses a global store, `tl.debug_barrier`
and a cross-warp read of the preceding diagonal. Its generated reverse
lost contributions nondeterministically for a 65 by 66 lattice. Run
`python benchmarks/nemo/repro/barrier.py` to isolate this without NeMo.
On dev35 the one-warp control gave an exact inverse rotation, while
one four-warp run missed 44 of 128 entries. The generated IR lacked an
inter-iteration barrier between reverse scatter additions and the next
reads. Dev36 preserves this synchronization in the reverse sweep.
The integrated primal still carries the previous diagonal directly
through the loop. Dev36 inverts its masked register rotation with one
gather, eliminating a loop of per-lane reductions.

Both original empty and invalid exits now share a branch, preserving
the distinction between infinity and NaN. An unreachable terminal state
has infinite loss and zero gradient. The alpha table is still written
and returned. It is a passive saved output. The diagonal loop runs to
the same data-dependent length, explicitly capped at a power of two
covering the padded shape. The cast to 32 bits precedes the cap so the
compiler can bound scratch. The caller retains the target-only FastEmit
scaling. FP16 and BF16 scores are widened to the recurrence precision
before differentiation to keep FP32 gradient accumulation.

All 93 loss and pruning tests passed, including repeated multi-warp
checks in both directions, FastEmit, clamping and invalid lengths.
Against FP64 CPU autograd, the largest relative L2 error of the VTC
arm was 3.17e-7 across the two FP32 cases and 8.83e-16 on a 65 by 66
FP64 lattice. Both arms also passed FP16 and BF16.

To isolate two separate tape-lowering issues, run
`python benchmarks/nemo/repro/loop.py bounded` for the passing control.
With `unbounded` the compiler reports
`cannot prove a constant upper bound for Triton tape length`. This is a
documented limitation for GPU lengths. With `exits` the bounded loop
has two early returns. On dev35 the generated MLIR still contained
Enzyme cache operations and Triton reported an unregistered dialect.
Dev36 runs Enzyme's dead-cache cleanup once more if a cache survives
reverse simplification. Both bounded probes now pass. A separate nested
conditional originally produced `memref.cast ... unsupported use of a
Triton tape`. The integrated kernel keeps the explicit bound and
single exit.

The separate `rnnt-loss/large-fp32` diagnostic uses the 65 × 66
lattice of the FP64 case. The frozen target gradient exceeded both FP32
limits at seed 42 (relative L2 1.19e-5, relative maximum 1.89e-5).
VTC reached 1.62e-6 and 2.43e-6. Each complete path emits each target
once and consumes one blank per frame, so the corresponding gradients
must each sum to the negative loss cotangent. The largest target sum
error on the first example was 1.58e-5 for NeMo and 1.65e-7 for VTC.
Replaying the same FP32 inputs in FP64 reduced NeMo's error to 1.25e-14.
This is consistent with cancellation in the handwritten expression
that subtracts the sequence log likelihood from a sum of log scores.
Run `python benchmarks/nemo/repro/lattice_accuracy.py ref` (expected
FP32 failure) and repeat with `vtc`. This case has no timing ratio.

### Packed CTC

One reverse differentiates the original alpha recurrence. The conventional
gradient of this API is for **logits**. For independent log scores, the
derivative of the alignment term alone omits every class outside the
target. The reverse specialization includes the log partition function
of each frame in the primal likelihood. For the supplied normalized base
distribution `b`, the partition is
`Z(x) = 1 + sum(exp(x) - exp(b))`. This is the ordinary logit partition
centered at `Z(b)=1`. The base is a passive alias. At `x=b` the correction
is exactly zero even for quantized log probabilities. AD differentiates
the log of this partition and the alignment recurrence together. There is
no post-hoc formula for the gradient.

The first and last states use additive log transition weights. Computing
log of zero for unreachable paths retains the undefined derivative of
an impossible alignment. Strong zero and the caller's `zero_infinity`
seed mask suppress it for ignored losses. Empty sequences use an early
exit, and a shape-derived bound covers every possible frame count on
a graph replay. The original forward still writes alpha. The combined
reverse omits its writes and reads no saved alpha. The saved-output
specialization used to reject the nested class loop for 1,027 classes
with `saved-output-args requires known pointer accesses`. Run
`python benchmarks/nemo/repro/saved_reduction.py`. Dev36 traces nested
scratch views to their private allocation. Both class-block counts now
pass. Marking the loss as saved did not change the native reverse
instructions in the five cases tested. The reverse uses a fresh zero
buffer even for gaps and slack. A zero-width label array
gets a one-element unread placeholder because VTC cannot verify disjoint
storage for an empty tensor and a borrowed output seed.

All 57 tests passed including packed replay, three new direct nonuniform
VJP checks and a revised production oracle. On the unchanged 667-frame
upstream test, the generated gradient differed from padded FP32 by up
to 4.18e-4, outside the original 1e-4 tolerance. The padded FP32 and
handwritten beta recursions both missed the CPU FP64 gradient by up to
4.40e-4, consistent with cancellation when combining large log scores.
VTC missed by at most 7.69e-5. The fork keeps the original FP32 forward
check and compares the gradient against FP64 at the original tolerance.
Run `python benchmarks/nemo/repro/ctc_accuracy.py ref` (expected failure)
and repeat with `vtc`. A separate wide-class diagnostic missed the
runner's relative L2 threshold of 3e-6 for the original gradient
(3.915e-6) and passed for VTC (8.02e-7). Normal FP32, FP16 and BF16
packed comparisons pass in both checkouts.

The packed capacity bound can greatly overestimate the longest sequence.
A probe with 4,002 rows and 1,027 classes used roughly 232 MiB of peak
extra memory during reverse. Investigate ragged scratch sizing and replay
of read-only aliases before increasing the batch size.

### Channels-last depthwise convolution

The unmodified primal now supplies all three gradients through a single
reverse launch. It replaces separate input and parameter kernels. Its
forward tile candidates and autotune keys also feed a separate reverse
autotuner. Raw tensors are visible to Triton's reset hooks. Each trial
starts with zero gradient buffers and borrows the cotangent. The new
wrapper retains a reference to the existing cast bias, alongside the
features, filter and cloned lengths. Reverse widens already rounded
input values to match the primal's FP32 loads and accumulation. Overlap
and weight sharing can produce contended atomics. Future comparisons
should include both the atomic schedules and the cost of widening.

All 35 fast subsampling tests passed, including the new isolated FP64
asymmetric-padding test with edited lengths. A separate two-candidate
trial verified initialization, reuse and zero cotangents. The runner
passed FP32 symmetric and asymmetric, FP16 and BF16 in both checkouts.
The largest VTC relative L2 error in FP32 was 2.29e-7.

### Fused subsampling

The generated derivative takes the mel features as passive and all five
parameter pointers as active. The original caller maps the two packed
tap gradients back to one depthwise filter. It also retains the cast
depthwise bias. The primal explicitly selects zero for nonpositive
preactivations, matching PyTorch's ReLU convention at zero. It casts
the left dot operand to the mel dtype, an identity in forward. This lets
the reverse use FP32 accumulation buffers for the widened parameters
without changing the tensor-core arithmetic. The tuning adapter and
cotangent rules are the same as in depthwise convolution.

All 37 fast subsampling tests passed, including exact FP64 checks of
both padding modes and all four parameters. Both arms passed all five
runner configurations. In the Gaussian TF32 case both had maximum
relative L2 error 8.21e-4. The FP32 dyadic controls were exact. Separate
gradient atomics per tile and merging tap layouts are worth profiling.

#### TF32 ReLU boundary

The primary seed is 42. In a second full check at seed 2027, 57/58
comparisons passed. Both arms failed `subsampling/tf32` on dev37
and dev38, also reproduced on the unchanged dev35 baseline. The weight gradient
of the first convolution had relative L2 error 0.002285 and relative
maximum error 0.006993. Both exceed the original limits of 0.002 and
0.005. The bias gradient also failed when checked separately.

On the RTX 5090 the generated PTX feeds these FP32 operands directly
to a TF32 MMA. The [probe](repro/tf32_relu.py) models the effective
inputs by truncating the last 13 fraction bits of the mel features
and first convolution weights. This changes two valid ReLU decisions.
The preactivations at (batch, channel, row, column) = (0, 51, 3, 8)
and (1, 59, 1, 2) go from +0.000149 to −0.000821 and from −0.000884
to +0.000387. A small difference in the forward result changes which
terms contribute to the gradient.

The FP64 model evaluated at the truncated inputs matches the original
GPU output to 8.7e-8 relative L2 in both arms. Its autograd derivatives
agree within the same TF32 thresholds, including 4.11e-4 or less for
the weight gradient in relative L2. This diagnostic accounts for the
discrepancy. The benchmark still checks the original inputs, and the
first command below should fail on this stack.

```sh
python run-benchmark.py nemo --op subsampling --config tf32 --seed 2027 --check-only
python benchmarks/nemo/repro/tf32_relu.py ref
python benchmarks/nemo/repro/tf32_relu.py vtc
```

### Packed depthwise convolution

Reverse differentiates the original window and row lookup. The unused
flipped-filter specialization is gone. To keep the deterministic contract,
the reverse specialization assigns adjacent row programs different copies
of the input. Every window landing on the same copy is disjoint from all
other programs using it. It also broadcasts the taps and optional bias
over row programs. The bias is affine and the backward API has only a
presence flag, so its replay point is zero. The caller reduces copies
in a fixed order. These are temporary FP32 buffers within backward. No
per-program state survives forward. The original higher-order autograd
registrations still invoke the window and backward ops.

All 38 tests passed, including production determinism, second derivatives,
CUDA graph replay and compiled steps. Run with
`TORCHINDUCTOR_COMPILE_THREADS=1` if an Inductor worker cannot see the GPU.
All five runner cases passed FP64 checks and bitwise repeats. The width-32
BF16 case reported 255 registers and 264 spills in the generated kernel
versus 168 and 189 registers and no spills in the two original kernels.
Peak additional PyTorch allocations were 1,622,528 versus 3,079,680 bytes
respectively, and 176,128 versus 125,952 bytes in the smaller FP32 case.
These exclude driver scratch. Look at spill pressure and deterministic
scheduling of overlapping reductions before enlarging the windows.

### Packed relative-position attention

The forward still computes the position term with a batched GEMM and
launches the original online softmax. A shape-derived bound on the ragged
key loop permits scratch allocation. The quotient for a masked query
uses denominator one to keep inactive lanes finite. A runtime query tile
can replace the program index in reverse. No positional matrix or dropout
mask is retained. The reverse reads the original seed for Philox, takes
the saved log-sum-exp as passive, and differentiates Q, K, V and the
position term. It replays the rounded inputs in FP32 to keep large
cotangents finite before scaling. The two original batched GEMMs then
propagate through the position factors.

Keys and values are shared across query tiles. To retain deterministic
accumulation, the caller launches the generated reverse once per query
tile in order, with heads and utterances in parallel. No zero-on-entry
promise applies across that sequence. The forward and reverse keep their
original tile ladders and retry a smaller tile on a shared memory error
before any contribution is committed. For a longer sequence, parallel
deterministic reductions and reduced scratch per program could avoid
both the serialized launches and large temporary allocations.

All four comparison cases passed, including bitwise repeats. On dev35 the ragged
113-frame, 44-wide FP32 case used four generated launches and reached a
maximum relative L2 error of 3.69e-7. Each program reserved 50,688 bytes
of scratch and reported 432 spills. The default 13-frame case needed one
launch and 8,576 bytes per program. The original used three launches in
both cases. [Dev38](#masked-attention) cuts the ragged scratch to 16,896
bytes and spills to 280 with a maximum relative L2 error of 3.57e-7.
A separate 256-wide BF16 probe passed FP64 checks with a
maximum relative L2 error of 0.00278.

The two relevant upstream test classes passed 32 tests including dropout
mask parity, CUDA graphs, non-current devices, tile retries and a production
batch with more than 83,000 tokens. The 64-bit offset stress test skipped
on the 32 GiB GPU because its test fixture requires 64 GiB.

A separate FP64 check needs 18 GiB free. Run
`python benchmarks/nemo/repro/large_offsets.py ref` and then repeat
with `vtc`. It exercises the same forward and backward launchers using
a strided position term. Each head stride fits signed 32 bits but the
third head starts at element 2,147,483,712. The control uses 65,600.
The output, log normalizer, Q, K, V and position gradients all passed
at both offsets. The maximum relative L2 errors were 3.16e-7 in the
frozen tree and 2.42e-7 for VTC. This isolates address arithmetic from
the full-batch memory requirement.

### Fused RNN-T vocabulary projection

Both modes differentiate the same projection, streamed vocabulary
normalization and score selection. The public forward keeps its original
log-sum-exp store. Reverse skips the store and recomputes the reduction,
so the caller no longer retains this output. The optional saved-output
path originally hit the same nested-loop pointer analysis error as CTC.
With dev36, a trial retaining the forward log normalizer and marking
it as a passive saved output passed the atomic, chunked, production and
packed FP64 checks. Production still executed the dot loop and four
reductions, needed 603,648 scratch bytes per program and reported
308 spills versus 302 without the saved output. The caller keeps the
existing replay and frees the forward normalizer. A chunk
offset and a packed/dense switch let the original primal select rows for
backward-only pruning. Unused rows are masked before replaying the dot.
An explicit BF16 dot option preserves operand rounding when widening
active inputs for gradient accumulation.

* **Atomic** activates hidden states, weight and bias in one generated
  reverse. Each has a freshly zeroed gradient in the requested precision.
* **Chunked** replays the primal with the bias broadcast over the rows
  of a chunk. Only this argument is active. Its uncontracted VJP is
  the per-row logit cotangent for the caller's existing projection
  GEMMs. The caller sums the bias broadcast. No expanded tensor lives
  across forward and backward. The 128 MiB budget counts both FP32
  copies and any BF16 cast, with NeMo's minimum of 256 rows. The
  original tile candidates remain available, including descriptors.
  The old fixed group size for distributing vocabulary tiles across
  the grid no longer applies to the loop within a program.

All 300 projection, pruning and integration tests passed. Six additional
production tests exercised fixed tiles at 640 hidden channels and 1,025
classes. All seven runner cases passed both arms, including the forced
three chunks (256, 256 and 232 rows). The largest VTC relative L2 error
was 2.65e-7 or less for FP32 and 0.00248 for the BF16 production shape.

Three opportunities stand out on the tested RTX 5090.

* Run `python benchmarks/nemo/repro/dynamic_grid.py`. With runtime
  lengths 32, 17, 64 and a callable grid, VTC compiled a new variant on
  each call with `zeroed_grad_args`, versus one total without the promise.
  The latter preserves NeMo's dynamic-shape tests. The caller still
  initializes gradients explicitly and resets each autotuning trial.
  Separating the optimization from grid specialization could enable both.
* Run `python benchmarks/nemo/repro/chunk_resources.py`. The first FP32
  chunk tile (128, 32, 128 with four warps and four stages) needed
  114,688 shared bytes in reverse on dev36, exceeding the 101,376-byte
  limit. It now passes on dev38 with 57,344 shared bytes and 258 spills.
  The comparison uses the second (128, 64, 128 with four warps and three
  stages) in both arms. This tile works but reported 4,826 spills on
  dev35, 4,464 on dev36 and 274 on dev38 versus 1,190 in the original.
  Check these two configurations separately when studying register pressure.
* Run `python run-benchmark.py nemo --op rnnt-joint --config production --check-only`.
  Dev35 through dev38 used 603,648 bytes of global scratch per program.
  The backward phase peaked at 8,630,784 additional bytes versus
  5,095,424 for NeMo. Explore replaying less of the normalization and
  avoiding physical copies of broadcast inputs.

### Zero-sized inputs

The five affected integrations passed a combined 218-test rerun with
empty inputs included. Without guards, VTC's disjoint-storage check
rejected null data pointers even on fully masked loads. RNN-T KL, log
probabilities and the lattice now handle empty outputs directly. For
nonempty blank scores with zero-width transcripts, the target pointer
can address an unread placeholder. Depthwise convolution and fused
subsampling also distinguish zero output length from padded windows
with no input frames. The latter still run AD to propagate bias
gradients. These are caller-side fixes. The regression tests live with
their respective operators.

### Fused RNN-T vocabulary projection with consistency KL

The paired primal shares the two backward modes of `rnnt-joint`. The
public forward still computes its online weighted sums and its separate
label and blank projections. In reverse, the same kernel selects the
label and blank logits in the vocabulary loop, so the row-wise bias,
pruning and mixed-precision projection stay aligned. It keeps NeMo's
nonpositive log probability limit. The caller scatters packed KL seeds
onto the lattice and makes the two halves of a chunk contiguous.

Each KL direction treats its own target as constant. Use
`vtc.stop_gradient` on that target's projected logits together with the
saved log normalizer. The replay evaluates the expected difference of
the logits against each detached target. It retains the normalization
terms in each direction because cancellation of their sum in the
symmetric **value** assumes that both distributions vary. This makes
the asymmetric teacher independent of a KL-only seed. The forward
saves no additional tensor for AD. The chunked caller uses the original
GEMMs and the same temporary bias broadcast described above.

All eight initial comparisons passed. The largest VTC relative L2 errors
were 7.23e-7 in FP32 and 0.00234 with BF16 operands. All 344 projection,
pruning and integration tests passed, including four new tests with
only a KL cotangent. Another 57 model-level tests passed, including
comparisons of training steps, validation, and two-pass pruning.

Run `python run-benchmark.py nemo --op rnnt-joint-kl --config production --check-only`.
The initial BF16 generated reverse reserved 596,736 bytes of global scratch per
program and the phase used 15,508,992 additional bytes versus 6,008,832
for the original. The small FP32 chunked variant reported 4,686 spills
versus 376. The new caller eliminates redundant target projections.
With the dev38 compiler, the production scratch drops to 299,520 bytes
per program and peak extra memory drops to 12,833,792 bytes. The FP32
chunked case reports 28 spills. Letting the two halves of a chunk keep
their original leading offsets would avoid a temporary concatenation.

All six paired fixed-tile production tests passed as well. Like the
six tests for the plain projection, they check every candidate that
fits the device. NeMo allows individually infeasible configurations
to raise Triton's resource error and requires a working tile in each
mode. These are correctness tests separate from the nightly tuning run.
