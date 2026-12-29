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

The full verification from a clean clone of the paired pins is in
progress. The final record will identify the runner revision and
summarize that run separately.
