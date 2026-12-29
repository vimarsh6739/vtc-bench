# NeMo correctness with VTC dev32

All 53 standard cases passed in both checkouts on 2026-12-29. For each
case the runner checked the primal outputs, every active gradient, zero
cotangents and repeated pullbacks. It verified that inputs and seeds
remained unchanged. The VTC arm also passed the two [reference diagnostics](#reference-diagnostics).
The separate [NeMo tests](UPSTREAM.md) cover model training, CUDA graphs,
autotuning behavior, additional tile shapes, dropout and higher derivatives.

## Run

The [verified benchmark revision](https://github.com/vimarsh6739/vtc-bench/commit/6c40f12e06cc8ed50c3911a9c2b642bb9d745f56)
pins the original and generated checkouts at [Speech f7475d248](https://github.com/NVIDIA-NeMo/Speech/tree/f7475d248b74d24d84f6304e2ae7d839e979d884)
and [Speech 57ec2135b](https://github.com/vimarsh6739/Speech/tree/57ec2135bcf594927696050ad2f0bc85b17d480f).
The run used a fresh clone, these two submodules, a new Triton cache,
[the runner's fixed configurations](README.md) and seed 42. No additional
compiler passes or tuning sweeps were used.

```sh
git submodule update --init -- nemo-ref nemo-vtc
python -m pip install --find-links /path/to/wheels -r requirements.txt -r benchmarks/nemo/requirements.txt
export JAX_PLATFORMS=cpu TRITON_PTXAS_PATH="$CUDA_HOME/bin/ptxas"
python -m unittest discover -s benchmarks/nemo
python run-benchmark.py nemo --op all --config all --check-only
```

| Component | Recorded build |
| --- | --- |
| GPU | NVIDIA GeForce RTX 5090, SM120, driver 575.57.08 |
| CUDA and ptxas | 12.9 and 12.9.86 |
| Python and OmegaConf | 3.13.13 and 2.3.1 |
| PyTorch | `2.12.0a0+git0d62256` at `0d62256a2b23365f8e1604297eb23a6545102aa8` |
| Triton | `3.9.0+git5155a9a3` |
| VTC | [0.1.0.dev32](https://github.com/EnzymeAD/vtc/commit/4285e412ddd5d7c96813331fc5f243e957b9c423) |
| Enzyme | `0.0.10+vtc.0ad2f3d54.716ea82b7` |

The CUDA 12, CPython 3.13 Enzyme wheel had SHA-256
`300ad306b16a212d6a598a3a0d17dd50fcd7b8d7d47cd5a52b6ea8ce7a40dd5a`.
The result JSON includes each compiled binary's digest, the toolchain
digests and the active launch parameters.

## Numerical results

The errors are maxima over output and gradient tensors, measured against
independent FP64 autograd. L2 is the norm of the error divided by the norm
of the oracle. L∞ uses maximum absolute values. The limits apply to **both**
arms. A score outside a packed lattice must also match its exact sentinel.
The precision column identifies the error limits used. BF16 and FP16
can have FP32 master weights or accumulation. The launch counts are
backward Triton calls in NeMo / VTC order. Additional GEMMs, reductions
and casts are included in phase timings.

| Precision | L2 limit | L∞ limit |
| --- | ---: | ---: |
| FP64 | 1e-11 | 1e-10 |
| FP32 | 3e-6 | 1e-5 |
| TF32 | 0.002 | 0.005 |
| FP16 | 0.002 | 0.005 |
| BF16 | 0.008 | 0.016 |

| Operator | Configuration | Precision | Calls | NeMo L2 | VTC L2 | NeMo L∞ | VTC L∞ |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| rnnt-logprobs | fp32 | FP32 | 1 / 1 | 3.58e-8 | 7.06e-8 | 7.85e-8 | 1.73e-7 |
| rnnt-logprobs | bf16 | BF16 | 1 / 1 | 0.00169 | 0.00207 | 0.00264 | 0.0052 |
| rnnt-logprobs | fp16 | FP16 | 1 / 1 | 0.000216 | 0.000316 | 0.000322 | 0.000522 |
| rnnt-logprobs | fp64 | FP64 | 1 / 1 | 4.87e-17 | 1.12e-16 | 1.86e-16 | 3.35e-16 |
| rnnt-logprobs | blank-only | FP32 | 1 / 1 | 4.15e-8 | 9.66e-8 | 6.28e-8 | 1.05e-7 |
| rnnt-kl | symmetric | FP32 | 1 / 1 | 3.19e-7 | 3.07e-7 | 2.38e-7 | 2.38e-7 |
| rnnt-kl | asymmetric | FP32 | 1 / 1 | 3.19e-7 | 3.28e-7 | 6.69e-7 | 6.69e-7 |
| rnnt-kl | bf16 | BF16 | 1 / 1 | 0.00165 | 0.00165 | 0.00221 | 0.00221 |
| rnnt-kl | fp16 | FP16 | 1 / 1 | 0.000206 | 0.000206 | 0.000226 | 0.000226 |
| rnnt-kl | fp64 | FP64 | 1 / 1 | 4.74e-16 | 5.67e-16 | 7.57e-16 | 1.14e-15 |
| rnnt-loss | fp32 | FP32 | 1 / 1 | 7.89e-7 | 1.65e-7 | 1.19e-6 | 1.51e-7 |
| rnnt-loss | time-short | FP32 | 1 / 1 | 9.34e-7 | 3.17e-7 | 9.13e-7 | 3.3e-7 |
| rnnt-loss | bf16 | BF16 | 1 / 1 | 0.0022 | 0.0022 | 0.00275 | 0.00275 |
| rnnt-loss | fp16 | FP16 | 1 / 1 | 0.000263 | 0.000263 | 0.000434 | 0.000434 |
| rnnt-loss | fp64 | FP64 | 1 / 1 | 1.51e-14 | 8.83e-16 | 4.17e-14 | 1.78e-15 |
| ctc | fp32 | FP32 | 1 / 1 | 9.98e-7 | 2.19e-7 | 2.35e-6 | 3.3e-7 |
| ctc | bf16 | BF16 | 1 / 1 | 0.00178 | 0.00178 | 0.00245 | 0.00245 |
| ctc | fp16 | FP16 | 1 / 1 | 0.000209 | 0.000209 | 0.000298 | 0.000298 |
| depthwise | fp32 | FP32 | 2 / 1 | 8.78e-8 | 1.51e-7 | 1.02e-7 | 2.04e-7 |
| depthwise | asymmetric | FP32 | 2 / 1 | 1.09e-7 | 2.48e-7 | 1.35e-7 | 2.72e-7 |
| depthwise | bf16 | BF16 | 2 / 1 | 0.00168 | 0.00168 | 0.00264 | 0.00264 |
| depthwise | fp16 | FP16 | 2 / 1 | 0.000213 | 0.000213 | 0.000301 | 0.000301 |
| subsampling | fp32 | FP32 | 1 / 1 | 0 | 0 | 0 | 0 |
| subsampling | causal | FP32 | 1 / 1 | 0 | 0 | 0 | 0 |
| subsampling | tf32 | TF32 | 1 / 1 | 0.000821 | 0.000821 | 0.00111 | 0.00111 |
| subsampling | bf16 | BF16 | 1 / 1 | 0.00226 | 0.0023 | 0.00266 | 0.00412 |
| subsampling | fp16 | FP16 | 1 / 1 | 0.000278 | 0.000267 | 0.000422 | 0.000422 |
| packed-depthwise | fp32 | FP32 | 2 / 1 | 8.24e-8 | 1.16e-7 | 1.18e-7 | 1.72e-7 |
| packed-depthwise | causal | FP32 | 2 / 1 | 1.04e-7 | 1.09e-7 | 1.47e-7 | 1.25e-7 |
| packed-depthwise | bf16 | BF16 | 2 / 1 | 0.00177 | 0.00177 | 0.00294 | 0.00294 |
| packed-depthwise | fp16 | FP16 | 2 / 1 | 0.000213 | 0.000213 | 0.00034 | 0.00034 |
| packed-depthwise | width32 | BF16 | 2 / 1 | 0.00169 | 0.00169 | 0.00262 | 0.00262 |
| rel-pos | fp32 | FP32 | 3 / 1 | 2.81e-7 | 3.23e-7 | 4.15e-7 | 5.92e-7 |
| rel-pos | ragged | FP32 | 3 / 4 | 4.16e-7 | 3.69e-7 | 5.46e-7 | 5.06e-7 |
| rel-pos | bf16 | BF16 | 3 / 3 | 0.00298 | 0.00295 | 0.00451 | 0.00451 |
| rel-pos | fp16 | FP16 | 3 / 3 | 0.000391 | 0.000385 | 0.000633 | 0.000548 |
| rnnt-joint | atomic | FP32 | 1 / 1 | 1.52e-7 | 1.6e-7 | 2.25e-7 | 1.87e-7 |
| rnnt-joint | chunked | FP32 | 1 / 1 | 2.06e-7 | 2.23e-7 | 2.25e-7 | 2.37e-7 |
| rnnt-joint | chunks | FP32 | 3 / 3 | 2.62e-7 | 2.64e-7 | 2.72e-7 | 2.72e-7 |
| rnnt-joint | packed | FP32 | 1 / 1 | 1.07e-7 | 1.14e-7 | 1.41e-7 | 1.2e-7 |
| rnnt-joint | bf16 | BF16 | 1 / 1 | 0.0023 | 0.0023 | 0.00349 | 0.00349 |
| rnnt-joint | fp16 | FP16 | 1 / 1 | 0.000216 | 0.000217 | 0.000249 | 0.000249 |
| rnnt-joint | production | BF16 | 1 / 1 | 0.00248 | 0.00248 | 0.00453 | 0.00453 |
| rnnt-joint | blank-only | FP32 | 1 / 1 | 1.54e-7 | 1.81e-7 | 1.5e-7 | 1.5e-7 |
| rnnt-joint-kl | atomic | FP32 | 1 / 1 | 2.05e-7 | 1.93e-7 | 2.66e-7 | 2.29e-7 |
| rnnt-joint-kl | asymmetric | FP32 | 1 / 1 | 7.23e-7 | 7.23e-7 | 8.99e-7 | 8.99e-7 |
| rnnt-joint-kl | chunked | FP32 | 1 / 1 | 2.76e-7 | 2.85e-7 | 5.26e-7 | 5.26e-7 |
| rnnt-joint-kl | chunks | FP32 | 3 / 3 | 2.56e-7 | 2.78e-7 | 2.74e-7 | 3.49e-7 |
| rnnt-joint-kl | packed | FP32 | 1 / 1 | 2.4e-7 | 1.94e-7 | 4.07e-7 | 3.03e-7 |
| rnnt-joint-kl | bf16 | BF16 | 1 / 1 | 0.00232 | 0.00232 | 0.00381 | 0.00381 |
| rnnt-joint-kl | fp16 | FP16 | 1 / 1 | 0.000709 | 0.000709 | 0.000864 | 0.000864 |
| rnnt-joint-kl | production | BF16 | 1 / 1 | 0.00234 | 0.00234 | 0.00382 | 0.00382 |
| rnnt-joint-kl | blank-only | FP32 | 1 / 1 | 1.22e-7 | 1.42e-7 | 1.78e-7 | 1.68e-7 |

## Reference diagnostics

```sh
python run-benchmark.py nemo --op all --config all --diagnostics
python benchmarks/nemo/repro/ctc_accuracy.py ref
python benchmarks/nemo/repro/ctc_accuracy.py vtc
```

The first two commands exited nonzero as expected. When target and blank
coincided, the frozen implementation dropped the blank cotangent. On a
wide vocabulary the original CTC logit gradient exceeded the FP32 L2
limit. The [tracking notes](TRACKING.md) give isolated examples.

| Case | Affected gradient | NeMo L2 | VTC L2 | NeMo L∞ | VTC L∞ |
| --- | --- | ---: | ---: | ---: | ---: |
| rnnt-logprobs/collision | `d_logits` | 0.2717 | 7.12e-8 | 0.5942 | 1.29e-7 |
| ctc/wide | `d_log_probs` | 3.915e-6 | 8.02e-7 | 5.927e-6 | 1.19e-6 |

In a separate 667-frame CTC test with the original 1e-4 absolute and
relative tolerances, 355 frozen gradient entries and 354 padded CUDA
FP32 entries exceeded the CPU FP64 tolerance. VTC had zero outside that
tolerance. This test compares gradients through the upstream log-softmax.

## Timing smoke check

The two commands below exercise single-kernel, multi-launch and combined
phase timing. Both timing arms ran on the same RTX 5090, a second card
on the shared host. The results verify the reporting and ratio direction.
Remeasure on an idle device before drawing performance conclusions.

```sh
python run-benchmark.py nemo --op rnnt-kl --phase both
python run-benchmark.py nemo --op rnnt-joint --config chunks
```

| Case | Phase | Scope | NeMo µs | VTC µs | VTC / NeMo |
| --- | --- | --- | ---: | ---: | ---: |
| rnnt-kl/symmetric | backward | kernel | 2.816 | 5.120 | 1.818× |
| rnnt-kl/symmetric | backward | phase | 2.816 | 7.008 | 2.489× |
| rnnt-kl/symmetric | forward-backward | phase | 6.495 | 10.752 | 1.655× |
| rnnt-joint/chunks | backward | phase | 276.702 | 1195.126 | 4.319× |
