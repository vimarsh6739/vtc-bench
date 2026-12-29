# Liger reverse performance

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
