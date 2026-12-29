# Liger reverse performance

## Dev35 normalization follow-up

[The compiler change](https://github.com/EnzymeAD/Enzyme-JAX/commit/315893296f94e125e106e6e510394e4035d81911)
reduced LayerNorm from **1.073× to 1.039×** handwritten Liger time and
RMSNorm from **1.186× to 1.113×**. GEGLU generated the same instructions.
The forward kernels, Liger checkouts, launch settings and VTC API stayed
the same. GEGLU, RMSNorm and LayerNorm use 2,048 rows of 4,096 BF16
elements and seed 42.

| VJP, BF16 | Dev34 / Liger | Dev35 / Liger | Liger µs | Dev35 µs | Dev35 step / Liger |
| --- | ---: | ---: | ---: | ---: | ---: |
| GEGLU | 1.172× | 1.172× | 14.66 | 17.18 | 1.801× |
| RMSNorm | 1.186× | 1.113× | 12.05 | 13.41 | 1.143× |
| LayerNorm | 1.073× | 1.039× | 13.63 | 14.16 | 1.013× |
| Fused-add RMSNorm | 0.917× | 0.907× | 33.01 | 29.94 | 0.995× |

Lower ratios are better. We timed only the three changed VJPs in the
order dev34, dev35, dev35, dev34 on a single RTX 5090. Each version's
ratio is the median of its two paired VTC/Liger ratios. The µs columns
give the separate medians from the dev35 pairs. The step includes all
device work in forward and backward. These controls use fresh dev34
measurements, so the baseline differs from the earlier table.
GEGLU reused one local measurement after the code, launch, hardware and
input fingerprints matched. Both arms reran correctness.

### Which compiler decision mattered

The reverse pass can prove that every program reads disjoint elements
of the incoming gradient and remove the store that clears them. It
also marked the load volatile to keep it early in matrix recurrences.
On these row reductions that decision caused system-scope loads
(`LDG.E.128.STRONG.SYS`). Dev35 uses ordinary vector loads when a single-stage
loop reduces a vector of the same width as the seed and carries only
vectors of that width. It retains synchronization, honors explicit volatile
loads and keeps the matrix scheduling rule.

This removed four system-scope load instructions from the LayerNorm
loop and two from RMSNorm. Register use stayed at 239 and 112 per thread
respectively, with no spills. Both kernels still accumulate shared
parameter gradients with FP32 atomic adds.

A separate control alternated the two generated kernels on the same
buffers. Only the compiler-added volatile flag differed in the Triton IR.
LayerNorm fell from 14.78 to 14.29 µs and RMSNorm from 13.65 to 13.23 µs.
Writing 256 MiB before each replay reduced the gains to 0.27 µs for
LayerNorm and 0.30 µs for RMSNorm. For both operators the new kernel
was faster in all ten warm comparisons and all six comparisons with
the extra write. Fused-add RMSNorm changed by less than 0.5% with warm
buffers. Its paired timing ranges overlapped.
All 77 archived FLA configurations across 38 definitions produced
unchanged optimized TTIR and machine code. We did not retime FLA.

GEGLU already issues three vector loads and two vector stores. Liger
overwrites its saved inputs. VTC preserves them and clears 32 MiB of
separate gradient buffers. A cache hint to retain gradient stores helped
on repeated buffers, but both variants took 16.19 µs after the 256 MiB
write. We kept the normal cache policy. See the
[destination-buffer control and RMSNorm reduction
tradeoff](#why-the-two-leading-gaps-remain).

### Reproduce dev35

Use the [runner instructions](README.md) with [VTC dev35](https://github.com/EnzymeAD/vtc/commit/9f3c7a7a42b4f1248d115b84fbab195eb7f0dc9f)
and repeat the measurements in [the dev34 control](https://github.com/vimarsh6739/vtc-bench/tree/1e406a5ddc34d59edb6351ae21e2695f9f377e02).
Use each checkout's pinned VTC and compiler wheels with the same visible
GPU, CUDA 12.9 ptxas, Triton 3.9 and `fast_math=True`.

```sh
python run-benchmark.py liger --op layer_norm --op rms_norm --op fused_add_rms_norm --retime
python run-benchmark.py liger --op geglu
```

## Dev34 follow-up

On the **14 selected single kernels**, the geometric mean of VTC time
divided by handwritten Liger time fell from **1.17× to 0.89×**. Seven
kernels had lower medians than Liger. Twelve were within 10% or faster,
up from six. GEGLU and RMSNorm still exceeded 1.10×. Full GPU steps
averaged **1.09×** by geometric mean, down from 1.22×.

These cases target earlier gaps and changed operators. The results
describe this subset of the 32 eligible single kernels. The
[MLP](#tensorcorereduce-and-mlp-precision) is a separate step comparison.
The [correctness runs](integration.md#correctness-evidence) cover all
37 paired functions.

### Paired BF16 timings

Times are µs. Lower ratios are better. The kernel columns measure a
backward launch (VJP) or a forward launch that produces both values
and gradients (joint). The GPU step sums device work across forward
and backward, including zero fills, casts, reductions and GEMMs.
Each ratio uses its own paired Liger run.

| Workload | Phase | Dev33 kernel ratio | Liger µs | Dev34 µs | Dev34 kernel ratio | Dev34 step ratio |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `geglu` | VJP | 1.296× | 14.27 | 17.54 | 1.229× | 1.852× |
| `rms_norm` | VJP | 1.340× | 11.62 | 12.96 | 1.116× | 1.140× |
| `layer_norm` | VJP | 1.465× | 13.41 | 14.53 | 1.084× | 1.020× |
| `cross_entropy` | joint | 1.073× | 21.25 | 22.72 | 1.069× | 1.262× |
| `dyt` | VJP | 1.085× | 10.98 | 11.68 | 1.064× | 0.913× |
| `poly_norm` | VJP | 1.022× | 15.81 | 16.16 | 1.022× | 0.820× |
| `tvd` | joint | 1.314× | 8.10 | 8.26 | 1.020× | 1.128× |
| `attn_res` | VJP | 1.126× | 27.39 | 27.26 | 0.995× | 1.121× |
| `grpo` | VJP | 1.673× | 6.56 | 6.37 | 0.971× | 1.094× |
| `fused_add_rms_norm` | VJP | 1.036× | 33.70 | 30.75 | 0.913× | 1.045× |
| `fused_ce_tvd` | VJP | 1.488× | 10.02 | 8.83 | 0.882× | 1.119× |
| `fused_linear_score_centering` | joint | 1.346× | 8.51 | 5.92 | 0.695× | 1.006× |
| `fused_linear_kl_div` | joint | 0.558× | 39.26 | 21.79 | 0.555× | 1.001× |
| `fused_linear_cross_entropy` | joint | 1.068× | 6.62 | 2.43 | 0.367× | 0.997× |

### What closed the largest gaps

* **GRPO and CE + TVD.** The generated VJP can reuse the selected log
  probability and saved reductions via `vtc.saved_value`. GRPO dropped
  from 10.98 to 6.37 µs. Reusing both normalizers and the student
  probability-weighted sign sum cut CE + TVD from 15.14 to 8.83 µs.
  See the [primal identities and tie convention](integration.md#interfaces-exercised-in-dev34).
* **Normalization.** One program accumulates parameter gradients over
  eight rows and reuses forward statistics on the full-width path.
  The LayerNorm step fell from 40.90 to 31.52 µs and the RMSNorm step
  from 37.15 to 27.62 µs. Fused-add RMSNorm consumes both output seeds.
* **TVD.** Disjoint 1,024-column tiles expose more parallelism. The
  caller sums the partial losses. The joint kernel went from 10.59 to
  8.26 µs while retaining a zero subgradient at ties.
* **Projected losses.** Score centering shares logits and a single
  normalizer, with detached policy weights and entropy. Its kernel
  went from 11.46 to 5.92 µs. At vocabulary size 2,048, four warps
  and one stage cut projected CE from 7.07 to 2.43 µs. The surrounding
  matrix multiplications dominate both steps.
* **Projected KL.** The compiler now replays immutable loads inside the
  compensation branch. Both the masked and guarded versions avoid
  saving the tiles. The first comparison showed 23.04 µs versus
  21.95 µs on dev33. Two more runs per version, in alternating order
  (33, 34, 34, 33), measured 21.76–21.79 µs for dev34 and 21.76–21.92 µs
  for dev33. The apparent slowdown did not reproduce.

### Why the two leading gaps remain

**GEGLU.** Liger writes gradients over its two saved inputs. VTC keeps
the inputs intact and initializes two separate gradient buffers. At
2,048 × 4,096 BF16 elements that costs 32 MiB and changes memory traffic
during the kernel. Increasing the generated launch to 16 warps gave
17.54 µs versus 14.27 µs for Liger, with a 41.95 versus 22.66 µs step.
Individual paired kernel ratios ranged from 1.128× to 1.268×.

A control kept the handwritten derivative arithmetic fixed and changed
the destination buffers and launch width in a temporary copy. The
eight-warp in-place row is the reference. At 16 warps the handwritten
kernel writing to separate cleared buffers took 17.09 µs. That accounts
for most of the gap. Reusing input storage would require proving the
inputs can be discarded. `zeroed_grad_args` promises initial zeros and
grants no permission to consume live inputs.

| Handwritten GEGLU destinations | Warps | Kernel µs | Step µs |
| --- | ---: | ---: | ---: |
| Reuse inputs | 8 | 14.27 | 22.69 |
| Separate, uninitialized | 8 | 22.75 | 31.62 |
| Separate, cleared | 8 | 18.24 | 42.85 |
| Reuse inputs | 16 | 13.34 | 21.66 |
| Separate, uninitialized | 16 | 19.90 | 28.61 |
| Separate, cleared | 16 | 17.09 | 41.86 |

**RMSNorm.** The remaining cost includes contention on FP32 weight
gradient additions. With eight rows per program, splitting the weight
gradient across 64 groups reduced the kernel from 14.08 to 10.43 µs
in a separate trial. Replicating weights and reducing partials increased
the step from 28.93 to 30.14 µs. The same tradeoff held for 2, 4, 8, 16
and 32 groups. A private gradient per program gave 9.95 µs for the
kernel and 33.86 µs for the step. The fork keeps the shared buffer.
Its three paired kernel ratios ranged from 1.106× to 1.152×.

## TensorCoreReduce and MLP precision

The MLP projection differentiates `silu(X @ G.T) * (X @ U.T)`. Different
programs contribute to the same three gradients. There are two rounding
points to consider.

1. **Inside a program.** [TensorCoreReduce](https://github.com/EnzymeAD/Enzyme-JAX/commit/b541b4db78636a1446398963f6e1690ec6f0b2cd)
   previously matched `tt.atomic_rmw fadd`. TMA descriptor loads produce
   `tt.descriptor_reduce add` in reverse, sometimes after a transpose.
   Matching those updates lets the pass use BF16 dot operands with FP32
   accumulation and remove the intermediate BF16 round trip when the
   destination is FP32.
2. **Between programs.** A BF16 gradient destination rounds each update.
   Pairing `vtc.Duplicated(x_bf16, dx_fp32)` with an FP32 buffer also
   [widens the gradient descriptor](https://github.com/EnzymeAD/Enzyme-JAX/commit/93e70938afc57dc12f9bca48f9be561074040e02).
   The wrapper rounds once after all programs finish. The caller still
   zeroes the input gradients.

The following experiment used the same compiler, a fixed 32 × 32 × 32
tile with four warps and one stage, and BF16 inputs and cotangent. Only
the post-AD pass flag and gradient buffer dtype changed. The error is the
largest relative L2 over dX, dG and dU after returning BF16, compared
with PyTorch FP64 on the same inputs. A second call with a zero seed gave
zero for every gradient. The isolated [projection test](https://github.com/vimarsh6739/Liger-Kernel/blob/2b457b98761fae091895936e718de4e75431fa62/test/transformers/test_mlp.py#L362)
requires less than 0.30%.

| TensorCoreReduce | Gradient buffers | Registers | Spills | Worst relative L2 |
| --- | --- | ---: | ---: | ---: |
| Off | BF16 | 255 | 20 | 0.561% |
| On | BF16 | 117 | 0 | 0.558% |
| Off | FP32 | 255 | 24 | 0.296% |
| On | FP32 | 119 | 0 | 0.235% |

The previous workaround copied all three inputs to FP32 for the VJP.
That path had less rounding error (0.171% in the same projection
test) and allocated an extra 1.50 MiB. The selected BF16 path uses
64 × 32 × 64 tiles and two stages here. It measured 0.235% in the
projection test, with 158 registers and zero spills.

The **full MLP step** went from 144.35 µs on dev33 to **120.87 µs**
on dev34, versus **126.02 µs** for Liger (0.959×). The three dev34
ratios ranged from 0.958× to 0.964×. Peak incremental tensor allocation
fell from 5.25 to 3.75 MiB, versus 2.75 MiB for Liger. The larger tile
and removing the FP32 copies both affect this result. One VTC projection
VJP replaces two handwritten launches, so there is no single-kernel
ratio for the MLP.

## Reproduce dev34

Use the [pinned reference](https://github.com/linkedin/Liger-Kernel/tree/b8acbbef029e0ee1de00a2b04c4c858d924387cf),
[updated fork](https://github.com/vimarsh6739/Liger-Kernel/tree/2b457b98761fae091895936e718de4e75431fa62),
[VTC dev34](https://github.com/EnzymeAD/vtc/commit/b40b0a7e62a921b46cf22e1453f8db8823354677) and
[Enzyme-JAX](https://github.com/EnzymeAD/Enzyme-JAX/commit/77c9f7192db854ef977bc7e98fed6df0455bb610).
The [dev33 checkout](https://github.com/vimarsh6739/vtc-bench/tree/4931d425bb25ac29554d744dc6c831733c5ea35f)
pins the earlier versions. Follow the [runner instructions](README.md)
in each checkout. To repeat just the leading gaps and the MLP, run

```sh
python run-benchmark.py liger --op geglu --op rms_norm --op mlp \
    --retime --report results/liger-leaders.json
```

The comparison used seed 42, representative BF16 inputs, fast math
in VTC, and a shared RTX 5090 with unlocked clocks. Both arms passed
independent FP64 and zero-seed checks. The [timing protocol](README.md#what-a-ratio-means)
checks hardware, input hashes, event sequences, launch metadata and
machine code. The first dev34 pass reused 25 of 30 arm measurements
and ran correctness checks again. The six additional dev33 controls
used the same GPU as dev34.

For GEGLU, RMSNorm and MLP on dev34 and for projected KL on both
versions, the reported times are medians of three per-arm medians.
The dev33 cross-entropy control uses the three repeats described below.
The MLP autotuners chose different schedules across repetitions.
Other entries use one paired run of three batches. Small differences
can reflect shared-device variation. The earlier dev33 screen below
covers a different set of kernels.

<details>
<summary>Earlier dev33 comparison</summary>

On the 16 cases selected for optimization, the geometric mean of
**VTC time / handwritten Liger time** went from **3.13× to
0.89×** for the differentiated kernel. The corresponding GPU
step went from 1.88× to 1.03×. VTC had a lower median
kernel time on 9 of 16. The slowest remaining kernel was GRPO.

This is a development screen on a shared RTX 5090 with unlocked clocks.
Small differences can be noise. These 16 were selected from the high
ratios in an initial scan of 32 single-kernel comparisons. They are a
biased subset. The geometric means give each selected case equal weight.

## Paired timings

Lower ratios are better. Times are µs. A VJP is one backward launch.
A joint kernel produces the loss and gradients together in forward.
The step sums all GPU activity in forward and backward. Spills are the
values reported by Triton for the generated kernel before and after
optimization.

| Workload | Phase | Initial ratio | Liger | VTC | Kernel ratio | Step ratio | Spills |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `grpo` | VJP | 3.69× | 6.56 | 10.98 | 1.67× | 1.21× | 0 |
| `fused_ce_tvd` | VJP | 3.57× | 10.18 | 15.14 | 1.49× | 1.35× | 66 → 0 |
| `layer_norm` | VJP | 2.13× | 13.50 | 19.78 | 1.46× | 1.32× | 0 |
| `rms_norm` | VJP | 3.79× | 11.68 | 15.65 | 1.34× | 1.55× | 0 |
| `tvd` | joint | 1.46× | 8.06 | 10.59 | 1.31× | 1.22× | 0 |
| `dyt` | VJP | 5.45× | 11.30 | 12.26 | 1.08× | 1.08× | 0 |
| `cross_entropy` | joint | 1.34× | 21.15 | 22.69 | 1.07× | 1.28× | 16 → 4 |
| `rope_strided` | VJP | 2.18× | 12.26 | 12.03 | 0.98× | 1.16× | 0 |
| `fused_linear_jsd` | joint | 3.36× | 17.54 | 16.64 | 0.95× | 1.00× | 120 → 14 |
| `qwen2vl_mrope` | VJP | 2.58× | 8.99 | 8.45 | 0.94× | 1.11× | 0 |
| `rope` | VJP | 2.66× | 8.48 | 7.94 | 0.94× | 1.14× | 0 |
| `jsd` | joint | 4.53× | 20.38 | 18.46 | 0.91× | 1.21× | 0 |
| `modulated_rms_norm` | VJP | 1.95× | 38.46 | 28.55 | 0.74× | 0.97× | 0 |
| `fused_linear_kl_div` | joint | 6.39× | 39.80 | 21.95 | 0.55× | 1.00× | 292 → 0 |
| `mhc_post_res` | VJP | 14.22× | 44.79 | 11.42 | 0.26× | 0.46× | 1438 → 0 |
| `llama4_rope` | VJP | 1.83× | 32.77 | 8.29 | 0.25× | 0.37× | 0 |

The MLP has a different boundary. Its generated backward uses one Triton
kernel for both gate and up projections. Liger uses separate kernels for
the preactivation and input gradients. The BF16 GPU step measured
144.35 µs versus 126.43 µs (1.14×). The VTC peak was 5.25 MiB versus
2.75 MiB, including FP32 buffers for more accurate gradient accumulation.
This case is excluded from the kernel ranking.

## What changed

* **Reverse launch choices.** The original mHC post-residual tile spilled
  1,438 registers. A reverse tile of 4,096 values and native activation
  storage brought the kernel from 637.14 to 11.42 µs with zero spills.
  Dynamic Tanh now tunes over row and feature tiles on the device.
  GRPO uses an eight-warp tile spanning the vocabulary in this case.
* **Losses.** Projected KL and JSD use smaller tiles. KL computes the
  compensated expression only for nearby distributions. Moving two
  masked loads to loop scope prevents 24 MiB of scratch. The peak
  returned to 52 MiB. The reduction from 254.18 to 21.95 µs for the
  KL kernel barely changes the step because of the projected GEMMs.
  JSD uses one program per vocabulary tile with a separate seed.
  Single-row CE gets the target from the dense load, avoiding a separate
  scatter into the logits gradient.
* **Rotary embeddings.** The differentiated primal has separate outputs.
  VTC can preserve and borrow incoming gradients when the corresponding
  primal is unused. Llama 4 also shares phases across heads. Reverse
  rules for Triton's join and split handle the adjacent real and
  imaginary components.
* **Normalization.** Multiple rows now contribute to each update to the
  affine parameters. The compiler can reuse saved means and reciprocal
  standard deviations, and can widen a final shared gradient reduction
  to FP32. These changes retain the original operator tolerances.

## Remaining gaps

* **GRPO.** The handwritten backward reuses the selected log probability.
  The generated path still computes the row maximum and the sum of the
  non-target masses to backpropagate a stable loss. Passing the final
  log probability or using it to shift the exponentials did not remove
  both reductions. A trial folding the sparse target update into the
  dense gradient increased register use from 112 to 138 and time from
  10.78 to 12.10 µs. It was discarded.
* **CE + TVD.** The caller reuses both saved log normalizers as shifts.
  It still differentiates the student normalizer and preserves a zero
  subgradient at equal probabilities. Recognizing the 64-bit target
  index cut register use from 128 to 112 and time from 15.84 to 15.14 µs.
* **LayerNorm and RMSNorm.** The saved statistics remove primal work.
  Shared parameter gradients still require reductions across programs.
  RMSNorm also pays for creating and combining partial weight gradients.
* **TVD.** Both implementations select zero at ties. The VJP also has a
  scalar output seed. Removing the seed clear saved less than 1% in
  isolation. Changing tile and warp counts did not close the gap.
* **Step overhead.** A faster kernel can still lose on copies, casts,
  zero fills and reductions. For example, JSD took 18.46 µs versus
  20.38 µs for the kernel and 80.96 µs versus 67.07 µs for the step.

## Reproduce the comparison

The [frozen reference](https://github.com/linkedin/Liger-Kernel/tree/b8acbbef029e0ee1de00a2b04c4c858d924387cf)
is the same on both runs. The [initial translation](https://github.com/vimarsh6739/Liger-Kernel/tree/e4f733e1895c0c721bc5c1dab5bde4d34a82ff0e)
used [VTC dev32](https://github.com/EnzymeAD/vtc/commit/4285e412ddd5d7c96813331fc5f243e957b9c423).
The [optimized fork](https://github.com/vimarsh6739/Liger-Kernel/tree/0baef53606831b8a71c4c819fa4b496c1c0b7b14)
uses [VTC dev33](https://github.com/EnzymeAD/vtc/commit/f1a2f03351f7e4aaf2d846b24bfe823ee53cea17) with
[Enzyme-JAX](https://github.com/EnzymeAD/Enzyme-JAX/commit/fae117104c0361af970e35636e37faed3f544abe).
Both use the default reverse pipeline with `fast_math=True`.

Follow the [runner instructions](README.md). Use the default representative
BF16 inputs with seed 42. For example, to repeat the three largest gaps
on one GPU, run the following from the repository root.

```sh
python run-benchmark.py liger --op grpo --op fused_ce_tvd --op layer_norm \
    --retime --report results/liger-slowest.json
```

The worker checks each implementation independently against FP64, including
gradients with zero seeds. The [protocol](README.md#what-a-ratio-means)
describes graph replay and caching. Unchanged binaries and matching
launches reuse earlier measurements on the same GPU. Cross-entropy and
projected JSD showed large batch variation. For those two final entries
we took the median of three fresh paired runs per implementation.
Cross-entropy ratios were 1.069×, 1.071× and 1.076×. The initial 2.06×
estimate for that optimized kernel did not reproduce.

The [integration notes](integration.md) cover numerical edge cases, the
operator tests and small standalone compiler probes.

</details>
