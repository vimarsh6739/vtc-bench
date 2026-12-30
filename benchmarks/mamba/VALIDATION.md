# Mamba validation

The [runner](README.md#correctness) checks every active input gradient
and forward result against CPU FP64 PyTorch. All twelve training
definitions have passed both arms at their representative precision.
The fork also has separate tests of the public APIs, recomputation
buffers, mixed precision and model integration.

## Checks at publication

* The candidate matrix included 25 FP32 cases, 21 FP16 cases and
  26 BF16 cases across 30 configurations. The precision-specific
  constraints are listed in [the setup guide](README.md#correctness).
* All seven single-scan wrapper tests and the six composed SSD tests
  passed. The latter compare against a token-wise FP64 recurrence.
  The three model tests and 32 lower-level tests in
  `tests/test_determinism.py` passed together on the fork.
* Eight SISO tests passed against independent FP64 attention. The large
  upstream tests print errors without asserting them. The
  [long-sequence check](TRACKING.md#long-sequence-siso-gradients)
  documents a composed BF16 accuracy limitation in both
  implementations. It also checks the two isolated VJPs.
* See [the upstream discrepancies](TRACKING.md#upstream-discrepancies)
  for the original SSD, SISO and TileLang test failures, and the
  extra SwiGLU branch checks.

## Additional storage checks

The [updated fork](https://github.com/vimarsh6739/mamba/commit/af1d0ce20b4504a40935eb6bfd64ec3117af6074)
adds 27 tests of double inputs, including selected mixed-dtype
operations. The new focused tests passed. Separate controls for
unsupported double configurations and strict replay comparisons
are in [the storage notes](TRACKING.md#double-input-storage).

## Clean checkout verification of the preceding pin

The [paired runner](https://github.com/vimarsh6739/vtc-bench/commit/000f94250140bf04e726e63b4fcfecd4e0a8a65f)
has passed all FP32 and FP16 cases in both phases. This covers 416
outputs and input gradients per checkout. The backward-only checks
used seed 42 and training checks used seed 43. Each cell in the last
two columns is the worst relative L2 error across VTC tensors.

| Precision | Pairs per phase | Backward | Training |
| --- | ---: | ---: | ---: |
| FP32 | 25 | 6.412e−7 | 5.884e−7 |
| FP16 | 21 | 0.0003738 | 0.0003664 |

All 74 fork regression tests passed. All 25 wrapper cases reran
with the expected forward and generated reverse launches. The
[public MIMO caller](TRACKING.md#fp64-check-of-the-public-mimo-caller)
also passed for its output and all 14 gradients in dense and
packed mode. A separate default run of all 12 operators matched
the input and cotangent fingerprints used in the precision matrix.

The final BF16 checks and smoke timings are still in progress.
In the first 46 training pairs, the independently tuned
forward settings matched on 17 pairs. Thirteen of those pairs also
had matching CUDA instruction bytes. See the
[comparison notes](TRACKING.md#compiler-observations) for the
interpretation of these differences.
