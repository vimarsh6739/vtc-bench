# Generative Recommenders validation

All 128 configurations passed across 36 primal definitions using `float32` and seed 42. The [runner guide](README.md) describes the FP64 checks and the [tracker](TRACKING.md) covers upstream discrepancies outside these configurations.

Run on NVIDIA GeForce RTX 5090 with driver 575.57.08, CUDA 12.9, Python 3.13.13, PyTorch `2.12.0a0+git0d62256`, Triton `3.9.0+git5155a9a3`, VTC `0.1.0.dev38` and Enzyme `0.0.10+vtc.8541ed3ef.716ea82b7`.

Reference [`8f2707d40`](https://github.com/meta-recsys/generative-recommenders/commit/8f2707d403571aec909c347ebe8abce4f596eb98) · Fork [`afcf7cfce`](https://github.com/vimarsh6739/generative-recommenders/commit/afcf7cfced7b6bf1a2935b09d855e0f80f0d171e) · Runner [`78731bfdc`](https://github.com/vimarsh6739/vtc-bench/commit/78731bfdc78799a519d45ebbd1f4a3b72aea813a)

Errors are the largest warmed relative L2 against FP64 across the listed cases for each definition. Y includes passive and replayed outputs. VJP includes all requested input gradients. The detail column identifies the largest VTC gradient error. A zero means exact agreement. Scratch is the largest generated reverse global scratch allocation in bytes per program. These checks include no timing.

Both checkouts passed three backward and three full-step replays per paired case. Each checkout tested 121 backward graphs, 119 full-step graphs and 2 eager full steps.

## One handwritten Triton backward launch

| Operator | Cases | Ref Y | Ref VJP | VTC Y | VTC VJP | VTC case and gradient | Scratch |
|---|---:|---:|---:|---:|---:|---|---:|
| `jagged-reverse` | 2 | 0 | 0 | 0 | 0 | — | 0 |
| `broadcast-add` | 1 | 2.76e-08 | 1.67e-07 | 2.76e-08 | 7.61e-08 | `default/d_b` | 0 |
| `concat` | 3 | 0 | 0 | 0 | 0 | — | 0 |
| `concat-prefix` | 1 | 0 | 0 | 0 | 0 | — | 0 |
| `concat-multi` | 3 | 0 | 0 | 0 | 0 | — | 0 |
| `concat-prefix-multi` | 1 | 0 | 0 | 0 | 0 | — | 0 |
| `concat-lb` | 3 | 0 | 0 | 0 | 0 | — | 0 |
| `split` | 3 | 0 | 0 | 0 | 0 | — | 0 |
| `split-prefix` | 2 | 0 | 0 | 0 | 0 | — | 0 |
| `split-multi` | 3 | 0 | 0 | 0 | 0 | — | 0 |
| `split-prefix-multi` | 2 | 0 | 0 | 0 | 0 | — | 0 |
| `split-lb` | 3 | 0 | 0 | 0 | 0 | — | 0 |
| `helion-split` | 2 | 0 | 0 | 0 | 0 | — | 0 |
| `tensor-concat-multi` | 2 | 0 | 0 | 0 | 0 | — | 0 |
| `tensor-concat` | 3 | 0 | 0 | 0 | 0 | — | 0 |
| `tensor-split-multi` | 3 | 0 | 0 | 0 | 0 | — | 0 |
| `tensor-split` | 3 | 0 | 0 | 0 | 0 | — | 0 |
| `layer-norm` | 3 | 6.49e-08 | 6.64e-08 | 6.49e-08 | 7.05e-08 | `default/d_x` | 0 |
| `hstu-attention` | 8 | 2.76e-07 | 2.74e-07 | 2.76e-07 | 2.64e-07 | `head-128/d_q` | 0 |

## Multi-launch backward

| Operator | Cases | Ref Y | Ref VJP | VTC Y | VTC VJP | VTC case and gradient | Scratch |
|---|---:|---:|---:|---:|---:|---|---:|
| `position` | 4 | 3.59e-08 | 1.05e-07 | 3.59e-08 | 1.85e-07 | `no-targets/d_t` | 0 |
| `jagged-bmm` | 5 | 1.11e-07 | 1.68e-06 | 1.11e-07 | 4.38e-07 | `split-k/d_w` | 0 |
| `addmm` | 4 | 1.82e-07 | 2.04e-07 | 1.82e-07 | 1.48e-07 | `transposed/d_x` | 0 |
| `aot-addmm` | 4 | 1.82e-07 | 2.04e-07 | 1.82e-07 | 1.48e-07 | `transposed/d_x` | 0 |
| `addmm-tma` | 3 | 1.61e-07 | 4.06e-07 | 1.61e-07 | 1.64e-07 | `multi-tile/d_w` | 50,048 |
| `weighted-layer-norm` | 6 | 5.15e-08 | 1.38e-07 | 5.15e-08 | 1.35e-07 | `traceable/d_bias` | 0 |
| `rms-norm` | 5 | 8.54e-08 | 1.01e-07 | 8.54e-08 | 2.48e-07 | `weight-only/d_weight` | 0 |
| `ln-dropout-rng` | 6 | 7.79e-08 | 1.19e-07 | 7.77e-08 | 1.78e-07 | `x/d_weight` | 0 |
| `ln-dropout` | 8 | 7.53e-08 | 1.24e-07 | 7.53e-08 | 1.85e-07 | `eval/d_weight` | 0 |
| `group-dropout` | 5 | 7.02e-08 | 3.08e-07 | 6.89e-08 | 2.68e-07 | `default/d_weight` | 0 |
| `helion-dropout` | 5 | 7.38e-08 | 1.15e-07 | 7.38e-08 | 1.66e-07 | `eval/d_bias` | 0 |
| `fp8-layer-norm` | 3 | 7.48e-08 | 8.28e-08 | 7.48e-08 | 1.64e-07 | `weight-only/d_weight` | 0 |
| `fp8-hstu-output` | 6 | 9.55e-08 | 1.39e-07 | 9.55e-08 | 1.92e-07 | `replay/d_bias` | 0 |

## Dormant persistent primal with the ordinary attention backward

| Operator | Cases | Ref Y | Ref VJP | VTC Y | VTC VJP | VTC case and gradient | Scratch |
|---|---:|---:|---:|---:|---:|---|---:|
| `hstu-persistent` | 2 | 1.86e-07 | 1.84e-07 | 1.86e-07 | 1.72e-07 | `default/d_q` | 108,624 |

## Supplementary AD without a reference backward

| Operator | Cases | Ref Y | Ref VJP | VTC Y | VTC VJP | VTC case and gradient | Scratch |
|---|---:|---:|---:|---:|---:|---|---:|
| `swiglu` | 4 | 2.55e-07 | — | 2.55e-07 | 2.37e-07 | `transposed/d_x` | 0 |
| `fp8-row-scale` | 3 | 4.75e-08 | — | 4.75e-08 | 1.26e-07 | `ties/d_x` | 0 |

## Full-precision training surrogate

| Operator | Cases | Ref Y | Ref VJP | VTC Y | VTC VJP | VTC case and gradient | Scratch |
|---|---:|---:|---:|---:|---:|---|---:|
| `fp8-addmm-surrogate` | 4 | 4.52e-08 | 1.99e-07 | 4.52e-08 | 1.45e-07 | `tail/d_w` | 0 |
