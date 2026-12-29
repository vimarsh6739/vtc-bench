# Single-kernel JVPs

Each comparison runs one upstream handwritten Triton kernel and one kernel
generated with `vtc.fwddiff(..., fast_math=True)`. Both write the primal and
one direction. The 14 cases cover 13 kernel definitions in six libraries.
rCM uses the same dense definition for self-attention and cross-attention.

## Quick start

Use the [VTC environment](../../README.md#artifact-evaluation) with CUDA
PyTorch, NumPy and Triton 3.9. Inputs are synthetic. No model checkpoints
or training stacks are required. Run from the repository root.

```sh
git submodule update --init -- reward-hacking-propensity-ref reward-hacking-propensity-vtc
python run-benchmark.py jvp --list
python run-benchmark.py jvp --op qgdn-pre --check-only
python run-benchmark.py jvp --op qgdn-pre
```

Use Bash to initialize all pairs and check correctness without timing.

```bash
git submodule update --init --jobs 4 -- \
    reward-hacking-propensity-{ref,vtc} MirrorOPD-verl-{ref,vtc} \
    DrainSinkhorn-{ref,vtc} latent-bounded-interfaces-{ref,vtc} \
    rcm-{ref,vtc} tvm-{ref,vtc} GRKV-{ref,vtc}
python -m unittest discover -s benchmarks/jvp
python run-benchmark.py jvp --op all --check-only --seed 42
```

The RTX 5090 validation host needed
`export TRITON_PTXAS_PATH=/usr/local/cuda-12.9/bin/ptxas` before running
Python. The default assembler on that machine failed the VTC smoke test.

## Workloads

Each case links to its original definition at the frozen revision. Shapes
are one configuration per case. They exercise tails, masks, different
activity patterns and low-precision arithmetic.

| Case | Single launch | Configuration and active inputs |
| --- | --- | --- |
| [`qgdn-pre`][qgdn-pre] | Causal depthwise convolution, SiLU and Q/K L2 normalization | FP32, sequences of 70 and 33 tokens, 80 groups of 128 channels, 192 padded slots. Raw projection varies. |
| [`qrope`][qrope] | Head RMSNorm and partial RoPE | FP32, 103 tokens, 16 heads of width 128 with gate columns. Raw projection varies. |
| [`opd-norm`][opd-norm] | RMSNorm | FP32, 257 rows of width 3,584. Activations and weights vary. |
| [`opd-rope`][opd-rope] | RMSNorm, RoPE and permutation | FP32, 257 tokens, 16 heads of width 128. Activations and weights vary. |
| [`opd-swiglu`][opd-swiglu] | SwiGLU | FP32, 257 rows, intermediate width 2,816. Gate and up projections vary. |
| [`sink-update`][sink-update] | One Sinkhorn dual update | FP32, 16 problems of 131 × 197 points in 2D. Coordinates, opposite potential, marginal and regularizer vary. |
| [`sink-cost`][sink-cost] | Transport costs per row | Same geometry. Coordinates, both potentials and regularizer vary. The final sum over rows is outside the kernel. |
| [`region-norm`][region-norm] | Row RMSNorm with primal store enabled | BF16, 2 × 193 rows of width 1,024. Input varies. |
| [`region-qkv`][region-qkv] | K stream of convolution, RoPE and head conversion | BF16, 2 × 193 rows, four K heads of width 64. Packed QKV input varies. |
| [`region-attn`][region-attn] | Causal attention | BF16, two batches of four heads, length 193, width 64. Q, K and V vary. |
| [`wan-self`][wan-self] | Dense self-attention | FP16, two heads, 999 × 999, width 64. Q, K and V vary. |
| [`wan-cross`][wan-cross] | Fixed-prompt cross-attention | FP16, two heads, 999 × 257, width 64. Only Q varies. |
| [`wan-sparse`][wan-sparse] | MagiMask attention | FP16, two heads, five 83-token frames, width 64. Q, K and V vary. Each frame attends to itself, its predecessor and frame zero. |
| [`tvm-attn`][tvm-attn] | Luma attention with row statistics | FP16, four heads, length 253, width 64. Q, K and V vary. |

## Where the primal comes from

The frozen `<repo>-ref` checkout and the fork's `<repo>-vtc` checkout are
pinned independently. Each fork provides kernel-level VTC launchers.
The corresponding `benchmarks/<repo>/jvp.py` sets up both sides and the
independent reference. Full applications retain their original dispatch.

* [Qwen](../reward-hacking-propensity/jvp.py) ([VTC launcher](https://github.com/vimarsh6739/reward-hacking-propensity/blob/8277444ec7b0f0276bf2f14142c65c5c45ed75a5/main/influence/kernels/vtc_jvp.py)) already has a `HAS_T=False`
  specialization for these two kernels. It removes the analytical tangent
  code. `vtc.Duplicated(x, dx)` and `vtc.Duplicated(y, dy)` select the
  direction and result. Weights, scales and indices use `vtc.Const`.
  Both projections use the same per-token power-of-two scale. Separately
  scaled directions would need a change of coordinates before this launch.
* [MirrorOPD](../MirrorOPD-verl/jvp.py) ([VTC launcher](https://github.com/vimarsh6739/MirrorOPD-verl/blob/13904cf02a5c7f2bc44ecb07bdce627895863801/examples/mirroropd/research/backends/_jvp_vtc.py)) uses one contiguous direction
  (`K=1`). Runtime `K=0` still compiles a direction loop. A null tangent
  pointer in the fork specializes it away. This path uses native Triton
  FP64 `rsqrt` and `exp` to expose the math to AD. The analytical path
  retains libdevice. Both launches disable FP fusion.
* [Region kernels](../latent-bounded-interfaces/jvp.py) ([VTC launcher](https://github.com/vimarsh6739/latent-bounded-interfaces/blob/918a6eb893d0846943e3f8fc21b608956cb79fc1/backbones/transformer/ops/triton/region_vtc.py)) specialize to `R=0`
  for AD. Attention needed a guard around lane zero. All cases use a full
  sequence and one direction. The application often suppresses primal
  stores for cached QKV and RMSNorm results. Both sides here enable
  `EMIT_PRIMAL` or `EMIT_Y`. The QKV wrapper normally launches three
  kernels. Only its K launch is timed.
* [rCM](../rcm/jvp.py) ([VTC launcher](https://github.com/vimarsh6739/rcm/blob/be70e0b583a2cedd3cac81e75c8029c604233f65/rcm/utils/flash_attention_vtc.py)), [Luma](../tvm/jvp.py) ([VTC launcher](https://github.com/vimarsh6739/tvm/blob/3485e3bed35f20c748166bb407c6c9eb49d2d1b5/jvp_utils/ryu_vtc.py)) and
  [DrainSinkhorn](../DrainSinkhorn/jvp.py) ([VTC launcher](https://github.com/vimarsh6739/DrainSinkhorn/blob/d668cacb083541ca08409baee6452aa1391183de/src/drainsinkhorn/_geometry_jvp_vtc.py)) fuse the primal and derivative.
  The forks guard tangent-only statements in place. The [source test](test_primal_sources.py)
  verifies that enabling those statements restores the pinned function's
  syntax tree. Disabling them leaves no reads of the analytical tangent
  arguments. Each attention loop has two `tl.dot` call sites in the primal
  and six in the joint program. These counts describe source code.
  They do not measure programming time or generated instruction count.
* rCM's training module imports a FlashAttention backward extension.
  The runner loads just the decorated forward kernels and tuning lists
  from both checkouts. Both write log-sum-exp. In cross-attention, the
  reference takes zero K and V directions and VTC marks K and V constant.
  Luma also writes the log-sum-exp direction via `Duplicated(M, MU)` and
  the primal denominator `LI`. Only valid rows of padded statistics are checked.
* DrainSinkhorn receives prepared points and their squared norms. VTC
  needs the directions of those cached norms, `2 * (x * dx).sum(-1)` and
  its counterpart for Y. They can be reused across iterations. Preparation
  is outside these per-kernel timings. The FP64 oracle uses point differences
  directly.

## Validation and timing

Each checkout runs in a separate process. The runner resets the seed for
each case, fingerprints inputs and verifies one warmed Triton launch.
It checks the VTC entry point, software versions and GPU identity.
Each returned tensor is checked independently against a CPU FP64
`torch.func.jvp` calculation or the corresponding FP64 statistic. Both
error limits are relative to the reference tensor's corresponding norm.

| Output dtype | L2 | Linf |
| --- | ---: | ---: |
| FP32 | 0.000003 | 0.00001 |
| FP16 | 0.002 | 0.005 |
| BF16 | 0.008 | 0.016 |

Default runs require matching grids, warps and stages. rCM uses a 64 × 32
tile with four warps and three stages. DrainSinkhorn uses the upstream
fixed preset. `--autotune` lets those two libraries search the upstream
candidates independently on each side. Keep tuned runs separate.

```sh
python run-benchmark.py jvp --op wan-cross --autotune --output-dir results/jvp-tuned
```

After compilation and warmup, the profiler records three groups of 59
CUDA graph replays. It must see exactly one event for the expected kernel
per replay. The runner takes the median of the middle 17 durations in each
group, then the median across groups. **VTC / upstream time** below 1 means
VTC is faster. Timings in `results/jvp/<op>.json` are reusable for matching
inputs, scalar arguments, GPU, software, kernel code and launch schedule.
The code hash covers the native text section when `llvm-readobj` is available
and the complete cubin otherwise. Correctness always reruns. Use `--retime`
to replace a matching measurement. `--check-only` skips the timing cache.

## RMS normalization JVP performance

Both MirrorOPD RMS kernels now run faster than their handwritten JVPs.
These runs compare [dev31](https://github.com/EnzymeAD/vtc/commit/560159606d6fec0be09e5c692484bd8e7d665ee9)
and [dev32](https://github.com/EnzymeAD/vtc/commit/4285e412ddd5d7c96813331fc5f243e957b9c423) against the frozen
upstream on an RTX 5090 with `fast_math=True` and seed 42.
We remeasured these two cases for both versions. Each ratio
uses upstream from the same run. The last column repeats dev32 in
the opposite order. Lower is faster.

| Kernel | dev31 / upstream | Upstream (µs) | dev32 (µs) | dev32 / upstream | VTC first |
| --- | ---: | ---: | ---: | ---: | ---: |
| [`opd-rope`][opd-rope] | 1.093× | 34.977 | 28.481 | 0.814× | 0.814× |
| [`opd-norm`][opd-norm] | 1.063× | 35.009 | 33.888 | 0.968× | 0.967× |

For `z = mean(x²) + eps` and `r = rsqrt(z)`, forward AD emitted
`mean(dx*x + x*dx) * (-r / (2*z))`. The [post-AD rewrite](https://github.com/EnzymeAD/Enzyme-JAX/commit/fd1572ee33ea06f400c5851f62515fdf911adcd5)
cancels the twos, uses `r*r` for `1/z` and shares one reciprocal width.
Both kernels go from three FP64 divisions in PTX to one. Upstream has
two. If the only uses of `dr` multiply it by `x`, a [second rewrite](https://github.com/EnzymeAD/Enzyme-JAX/commit/0ad2f3d54361f4296d2055697bc234a033154819)
reuses `x*r` in `(x*r) * (-mean(x*dx)*r*r)`.

Both upstream and dev31 reduced the two RoPE halves separately.
Dev32 adds matching lanes first, then reduces the sum of squares and
the tangent dot product together with separate FP64 accumulators.
RoPE goes from 48 shuffle instructions to 24 and from seven barriers
to two in the compiled kernel. RMSNorm goes from three barriers to two.
The paired reduction doubles shared memory to 32 and 128 bytes per
block respectively. Neither kernel spills. The change in summation
order can affect rounding.

Both implementations passed independent CPU FP64 checks on all 14
cases and a second seed (47) on these two. The other 12 had matching
code and launch signatures, so their cached timings were reused.
The geometric mean across all 14 went from 0.867× to 0.844× upstream time.

### Isolating the arithmetic cost

Separate diagnostic runs on two shared RTX 5090s varied one part of
the post-AD expression at a time. The entries show VTC / upstream time
on GPU A and GPU B, each relative to its own upstream control. These
probes retained the original reductions and divisions by the row width.

| Change to dev31 | RoPE (A / B) | RMSNorm (A / B) |
| --- | ---: | ---: |
| Unchanged | 1.094× / 1.095× | 1.063× / 1.064× |
| Cancel factors of two only | 1.064× / 1.066× | 1.005× / 1.006× |
| Use r² for 1/z only | 1.029× / 1.030× | 1.045× / 1.046× |
| Both arithmetic changes | 0.999× / 1.005× | 0.986× / 0.993× |

The extra division mattered more for RoPE. RMSNorm spent more time
doubling each product over its much wider rows. Together the two
changes recovered most of the gap on both GPUs.

## Attention and SwiGLU JVP performance

On an RTX 5090, the six changed kernels went from a geometric mean of
1.036× upstream time with [dev30](https://github.com/EnzymeAD/vtc/commit/a5607c1c7ad1125ef8bd942e54dd88dbe30d8cff)
to 0.931× with [dev31](https://github.com/EnzymeAD/vtc/commit/560159606d6fec0be09e5c692484bd8e7d665ee9).
Both use `fast_math=True`, seed 42 and the same fixed launches. Each
ratio divides VTC time by the handwritten kernel measured in the same
run. The last column repeats dev31 with the order reversed.

| Kernel | dev30 / upstream | Upstream (µs) | dev31 (µs) | dev31 / upstream | VTC first |
| --- | ---: | ---: | ---: | ---: | ---: |
| [`wan-sparse`][wan-sparse] | 1.140× | 15.552 | 15.776 | 1.014× | 1.023× |
| [`wan-self`][wan-self] | 1.119× | 40.961 | 40.769 | 0.995× | 0.996× |
| [`opd-swiglu`][opd-swiglu] | 1.112× | 51.777 | 45.952 | 0.887× | 0.888× |
| [`tvm-attn`][tvm-attn] | 1.099× | 24.289 | 25.120 | 1.034× | 1.036× |
| [`wan-cross`][wan-cross] | 0.787× | 13.025 | 9.248 | 0.710× | 0.705× |
| [`region-attn`][region-attn] | 1.011× | 11.681 | 11.584 | 0.992× | 0.997× |

* [Online attention](https://github.com/EnzymeAD/Enzyme-JAX/commit/57f99ced404a284ffdb68c12817748ba5f948f58)
  drops from five reductions to three by omitting a cancelling shift
  derivative before forward AD. In `wan-sparse` the compiler follows the
  three normalization values through two nested loops without inspecting
  the sparsity pattern. Register use falls from 255 to 232 and spills from
  two to zero. TVM stores the raw mass through a write-only `Const`
  argument. Requesting that mass's tangent disables the rewrite.
* [Stable FP64 sigmoid](https://github.com/EnzymeAD/Enzyme-JAX/commit/ea3f5eda2549dcfbcfc5d5b0c7be3a5b54515ccf)
  shares a reciprocal between the primal and derivative. SwiGLU goes
  from two exponentials and three divisions to one of each in TTIR.
* [Scheduling the independent dot first](https://github.com/EnzymeAD/Enzyme-JAX/commit/a1120a6ebc4a4bc48b263ea180985a97a64788f6)
  shortens the live range of the shared value tile. Without this change,
  `region-attn` took 12.19 µs after shift detachment in a separate probe.
  The two tangent products retain their accumulation order.

All 14 fixed cases passed the independent FP64 checks on both sides.
Only these six changed native code, and all six also passed with seed 47.
Including the eight unchanged cases with matching cached timings, dev31
took 0.868× upstream time across all 14 by geometric mean.

## Sinkhorn JVP performance

On an RTX 5090, both kernels use the fixed 16 × 64 preset, four warps,
three stages and grid (16, 9). The table gives warmed kernel times in µs
for the 2D problems above with seed 42. Each VTC ratio uses the handwritten
upstream kernel measured in the same run. Geometry preparation and the
final cost sum are outside the measured kernel.

| Kernel | VTC build | Upstream (µs) | VTC (µs) | VTC / upstream |
| --- | --- | ---: | ---: | ---: |
| [Update][sink-update] | dev29 | 7.968 | 12.384 | 1.554× |
| Update | dev30 | 7.937 | 4.320 | 0.544× |
| [Row cost][sink-cost] | dev29 | 7.425 | 10.816 | 1.457× |
| Row cost | dev30 | 7.455 | 3.552 | 0.476× |

[Dev30](https://github.com/EnzymeAD/vtc/commit/a5607c1c7ad1125ef8bd942e54dd88dbe30d8cff) uses two pre-AD
rewrites under `fast_math=True`. The caller and primal sources stayed fixed.

* [Expanding the two active coordinates](https://github.com/EnzymeAD/Enzyme-JAX/commit/a06e38aa20df36830f18c3078656b0ab693f1c3c)
  removes all three 32-wide padded dots in the JVP. Both kernels go from
  eight spills to zero. This change alone took update to 6.304 µs and cost
  to 3.520 µs.
* [Detaching the cancelling shifts](https://github.com/EnzymeAD/Enzyme-JAX/commit/cdfef9b59f0d576b4d63e4754f6cb85cde6932cd)
  in the online log-sum-exp takes update from five reductions to three.
  On its own it took 11.008 µs. Cost has no such recurrence.

Reversing measurement order gave 0.542× for update and 0.472× for cost.
Both sides passed the independent FP64 checks for seeds 42 and 47.
Dot expansion can change FP32 rounding. These fixed-step tests do not
measure how rounding affects convergence near a solver tolerance.
Of 14 fixed-schedule JVPs, only these two changed native code from dev29.
The other 12 were checked without retiming.

The 16 × 64 preset was fastest for both sides across the three upstream
tiles. In three separate autotuning runs, VTC cost selected 16 × 32 twice
(4.608–4.640 µs) and 16 × 64 once (3.520 µs).

```sh
git submodule update --init -- DrainSinkhorn-ref DrainSinkhorn-vtc
python run-benchmark.py jvp --op sink-update --retime
python run-benchmark.py jvp --op sink-cost --retime
```

## Verified setup

On an RTX 5090 with VTC dev29 and Triton 3.9, seeds 42 and 47 passed all
14 fixed-schedule cases on each side. These are the maximum relative L2
errors of the primary primal and tangent over both seeds, grouped by output
dtype. The auxiliary attention statistics passed their own FP32 checks.

| Output | Cases | Upstream primal | VTC primal | Upstream tangent | VTC tangent |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP32 | 7 | 2.30e-7 | 2.30e-7 | 1.40e-7 | 1.40e-7 |
| FP16 | 4 | 2.96e-4 | 2.96e-4 | 3.07e-4 | 4.24e-4 |
| BF16 | 3 | 1.91e-3 | 1.91e-3 | 2.39e-3 | 2.49e-3 |

The optional autotuning check also passed for `wan-cross` and `sink-update`.
The setup run timed only `qgdn-pre` to exercise CUDA graph capture and cache
reuse. Run the cases on an idle GPU for performance comparisons.

## Exclusions

| Survey cases | Reason |
| --- | --- |
| [`qnorm`][qnorm], [`qswiglu`][qswiglu], [`qgdn-post`][qgdn-post], [`qgate`][qgate] | The handwritten tangent uses its own FP16 packing exponent computed from tangent magnitudes. Differentiating primal packing alone would change the stored representation. |
| [`qscore`][qscore], [`opd-score`][opd-score] | Directional scores or partial reductions, with no matching primal result from the same launch. |
| [`qrow`][qrow] | The kernel returns intermediate scaled probability products and a row sum. The attention JVP is completed elsewhere. |
| [`qgdn-src`][qgdn-src], [`qgdn-walk`][qgdn-walk] | Separate tangent stages consume state computed outside the kernels. |
| [GRKV `key-cache`][key-cache] | Reads saved probabilities and output, writes partial key-direction contributions and needs a reduction. No matching single-launch primal. Both submodules stay at the same source revision. |

In [VTC dev29](https://github.com/EnzymeAD/vtc/blob/80a360a1c07281b327948e0cc6f8e86e6c14a621/vtc/_autodiff.py#L1074-L1086),
`saved_output_args` is a reverse-mode option. A forward `Const` input holds
a value fixed and supplies no derivative of how it was produced. That
distinction matters for GRKV's saved probabilities.

[key-cache]: https://github.com/pjunjie/GRKV/blob/1933fed6fa41b71ef67fdb34036767426e84c44d/grkv/kernels.py#L70-L100
[opd-norm]: https://github.com/WncFht/MirrorOPD-verl/blob/a9fb0c21d1117bdf976e8b94139e630258d4b06e/examples/mirroropd/research/backends/_jvp_triton.py#L65-L108
[opd-rope]: https://github.com/WncFht/MirrorOPD-verl/blob/a9fb0c21d1117bdf976e8b94139e630258d4b06e/examples/mirroropd/research/backends/_jvp_triton.py#L167-L207
[opd-score]: https://github.com/WncFht/MirrorOPD-verl/blob/a9fb0c21d1117bdf976e8b94139e630258d4b06e/examples/mirroropd/research/backends/_vocab_triton.py#L504-L535
[opd-swiglu]: https://github.com/WncFht/MirrorOPD-verl/blob/a9fb0c21d1117bdf976e8b94139e630258d4b06e/examples/mirroropd/research/backends/_jvp_triton.py#L298-L334
[qgate]: https://github.com/Jiaxin-Wen/reward-hacking-propensity/blob/9aa709513b4d3b1e323f8a01910d20ea60dae084/main/influence/kernels/attn_jvp.py#L90-L134
[qgdn-post]: https://github.com/Jiaxin-Wen/reward-hacking-propensity/blob/9aa709513b4d3b1e323f8a01910d20ea60dae084/main/influence/kernels/qjvp.py#L288-L340
[qgdn-pre]: https://github.com/Jiaxin-Wen/reward-hacking-propensity/blob/9aa709513b4d3b1e323f8a01910d20ea60dae084/main/influence/kernels/qjvp.py#L238-L285
[qgdn-src]: https://github.com/Jiaxin-Wen/reward-hacking-propensity/blob/9aa709513b4d3b1e323f8a01910d20ea60dae084/main/influence/kernels/gdn_jvp.py#L283-L332
[qgdn-walk]: https://github.com/Jiaxin-Wen/reward-hacking-propensity/blob/9aa709513b4d3b1e323f8a01910d20ea60dae084/main/influence/kernels/gdn_jvp.py#L381-L430
[qnorm]: https://github.com/Jiaxin-Wen/reward-hacking-propensity/blob/9aa709513b4d3b1e323f8a01910d20ea60dae084/main/influence/kernels/qjvp.py#L93-L120
[qrope]: https://github.com/Jiaxin-Wen/reward-hacking-propensity/blob/9aa709513b4d3b1e323f8a01910d20ea60dae084/main/influence/kernels/attn_jvp.py#L39-L87
[qrow]: https://github.com/Jiaxin-Wen/reward-hacking-propensity/blob/9aa709513b4d3b1e323f8a01910d20ea60dae084/main/influence/kernels/attn_jvp.py#L137-L165
[qscore]: https://github.com/Jiaxin-Wen/reward-hacking-propensity/blob/9aa709513b4d3b1e323f8a01910d20ea60dae084/main/influence/kernels/qjvp.py#L346-L366
[qswiglu]: https://github.com/Jiaxin-Wen/reward-hacking-propensity/blob/9aa709513b4d3b1e323f8a01910d20ea60dae084/main/influence/kernels/qjvp.py#L163-L202
[region-attn]: https://github.com/shaunlee8/latent-bounded-interfaces/blob/6fde7f2ddc79eddc08e4e7a5a4b64917ddba3907/backbones/transformer/ops/triton/region_jvp.py#L38-L52
[region-norm]: https://github.com/shaunlee8/latent-bounded-interfaces/blob/6fde7f2ddc79eddc08e4e7a5a4b64917ddba3907/backbones/transformer/ops/triton/region_jvp.py#L311-L326
[region-qkv]: https://github.com/shaunlee8/latent-bounded-interfaces/blob/6fde7f2ddc79eddc08e4e7a5a4b64917ddba3907/backbones/transformer/ops/triton/region_jvp.py#L158-L196
[sink-cost]: https://github.com/cis-aconiticacid/DrainSinkhorn/blob/d85ba7e47ab63b342c581fe2987c37947cd4639e/src/drainsinkhorn/_geometry_jvp_triton.py#L74-L115
[sink-update]: https://github.com/cis-aconiticacid/DrainSinkhorn/blob/d85ba7e47ab63b342c581fe2987c37947cd4639e/src/drainsinkhorn/_geometry_jvp_triton.py#L19-L65
[tvm-attn]: https://github.com/lumalabs/tvm/blob/331c01d5dab02b795ad74bb67ee1c52b6a41abd4/jvp_utils/ryu_triton.py#L88-L111
[wan-cross]: https://github.com/NVlabs/rcm/blob/ed3cb14dd936f92cdc9f9381af7369991509b41f/rcm/utils/flash_attention_jvp_triton.py#L104-L127
[wan-self]: https://github.com/NVlabs/rcm/blob/ed3cb14dd936f92cdc9f9381af7369991509b41f/rcm/utils/flash_attention_jvp_triton.py#L104-L127
[wan-sparse]: https://github.com/NVlabs/rcm/blob/ed3cb14dd936f92cdc9f9381af7369991509b41f/rcm/utils/flash_attention_jvp_triton.py#L239-L266
