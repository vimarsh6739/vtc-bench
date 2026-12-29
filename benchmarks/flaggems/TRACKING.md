# FlagGems kernel inventory

Reference [flagos-ai/FlagGems at eac28f879](https://github.com/flagos-ai/FlagGems/tree/eac28f87909f6412523c8d78fed3888f9e035b56).
The two submodules share [the fork](https://github.com/vimarsh6739/FlagGems/tree/vtc).
Changes are staged on [integrate/flaggems](https://github.com/vimarsh6739/vtc-bench/tree/integrate/flaggems).
The compiler baseline is [VTC dev32](https://github.com/EnzymeAD/vtc/tree/4285e412ddd5d7c96813331fc5f243e957b9c423).

## Review in progress

[Validated integrations](integrations.csv) gives each operator's exact source
path, line, hand-written counterpart, full fork commit and any primal changes.
The first 24 workloads cover 22 reverse kernels and two joint JVPs. GLU is
also a forward-mode primal. Its backward kernel is the second JVP primal.
That gives 23 distinct differentiated definitions in this checkpoint.
The CUDA tail comparison passed against FP64 on both checkouts for all 24.
The CLI and timing scopes are described in the [runner guide](README.md).


The unit is one source definition. Rank, shapes, dtypes, launch settings,
activity combinations and grid specializations are configurations. For
`@pointwise_dynamic` the scalar JIT definition identifies the operation.
Its generated tensor kernel is the entry point for differentiation.
Device helpers, backend overrides, explicit derivatives and primal definitions
are counted separately. A source match still needs a launch and numerical
checks before it counts as validated.

| Primal | Handwritten derivative | Scope | Progress |
| --- | --- | --- | --- |
| fused/swiglu.py · swiglu_kernel | dswiglu_kernel | One packed input and one output | [Pass](https://github.com/vimarsh6739/FlagGems/commit/5e5e4b7e0) |
| fused/geglu.py · geglu_kernel | dgeglu_kernel | Tanh GELU variant | [Pass](https://github.com/vimarsh6739/FlagGems/commit/a026457e6) |
| fused/reglu.py · reglu_kernel | dreglu_kernel | Autotuned ReLU gate | [Pass](https://github.com/vimarsh6739/FlagGems/commit/501d28e00) |
| ops/threshold.py · threshold_kernel | threshold_backward_kernel | Constant threshold and replacement | [Pass](https://github.com/vimarsh6739/FlagGems/commit/643312b2d) |
| fused/gelu_and_mul.py · gelu_none_and_mul_kernel | gelu_none_and_mul_grad_kernel | Both inputs active | [Pass](https://github.com/vimarsh6739/FlagGems/commit/11e3d15fc) |
| fused/gelu_and_mul.py · gelu_tanh_and_mul_kernel | gelu_tanh_and_mul_grad_kernel | Both inputs active | [Pass](https://github.com/vimarsh6739/FlagGems/commit/87831cc5d) |
| deprecated/silu_and_mul.py · silu_and_mul_kernel | silu_and_mul_grad_kernel | Both inputs active | [Pass](https://github.com/vimarsh6739/FlagGems/commit/d62db1efa) |
| deprecated/silu_and_mul_with_clamp.py · silu_and_mul_with_clamp_kernel | silu_and_mul_with_clamp_grad_kernel | Include clamp boundaries | [Pass](https://github.com/vimarsh6739/FlagGems/commit/72240b223) |
| ops/gelu.py · gelu_none | gelu_backward_none | Exact | [Pass](https://github.com/vimarsh6739/FlagGems/commit/151c7979c) |
| ops/gelu.py · gelu_tanh | gelu_backward_tanh | Approximate | [Pass](https://github.com/vimarsh6739/FlagGems/commit/1bd795181) |
| ops/_prelu_kernel.py · _prelu_kernel_func | _prelu_kernel_backward_kernel | Unreduced weight contributions | [Pass](https://github.com/vimarsh6739/FlagGems/commit/e1945ae9a) |
| ops/glu.py · glu_kernel | glu_backward_kernel | Two views of a packed input | [Pass](https://github.com/vimarsh6739/FlagGems/commit/e874bebd7) |
| ops/glu.py · glu_kernel | ops/glu_jvp.py · _glu_jvp_kernel | Forward AD. Handwritten ATen helper consumes the saved output and returns only its tangent | [Joint test passed](https://github.com/vimarsh6739/FlagGems/commit/558c37396) |
| ops/glu.py · glu_backward_kernel | ops/glu_backward_jvp.py · _glu_bwd_jvp_kernel | Higher order rule. Upstream tests supply independent saved gradient values | [Joint test passed](https://github.com/vimarsh6739/FlagGems/commit/ba70c8981) |
| fused/outer.py · _outer_dense | Two calls to mv | Multi-launch handwritten VJP | Separate comparison |

The host has RTX 5090 GPUs. The upstream import reports no device-specific
specialization for this model. Check the actual dispatch before including a
vendor implementation. Compiler work and performance tuning are out of scope.

## Repository-wide scan

[Source index](sources.csv) · [Generator sites](templates.csv) · [Scanner](inventory.py)

The initial AST scan covered 11,443 tracked Python files at the reference.
It found 23,260 distinct Triton JIT definitions and three Gluon functions.
Of the Triton definitions, 16,866 have entry-point evidence, 2,108 are
pointwise definitions with generated tensor entries, and 4,286 are device
helpers. The index includes 3,959 generic definitions, 103 under the NVIDIA
backend, 19,118 under other backends including the Gluon functions, and 83
outside the Python package. There are also 148 generator sites, including
alternative decorators for the same generated function. Do not add those
sites to the source count.

Each row identifies a file, definition line and name. The scanner recognizes
JIT aliases, the coalesce decorator and a manually wrapped Kunlunxin kernel.
The entry heuristic uses launch syntax, LibEntry, program IDs or writes.
Role and caller columns are leads for review. A helper can write memory,
a derivative can have an unrelated name, and a family can contain both
preparation and compute kernels. These counts do not imply 18,974 pairs.
The scan found two generic GLU JVP entries and five additional JVP-labelled
definitions under Enflame. Backend-specific dispatch is tracked separately.

## First checks

The three packed GLU derivatives use the existing forward kernels.
Each receives a zeroed packed input gradient. No output tape is needed.
ReGLU uses the original gated activation configurations and resets the
gradient for every LibTuner trial. Each operator passed its two upstream
quick tests plus one FP64 autograd test for masked sizes, noncontiguous
inputs, zero and repeated nonuniform cotangents.

The first 12 reverse cases passed direct checks against CPU FP64 PyTorch
autograd on both checkouts with the runner's default FP32 tail inputs.
The pointwise tests and threshold had 110 passes and two skips. The
GELU tests passed including new FP16, BF16 and FP32 near-cancellation
regressions. The 412 Ascend-specific cases were skipped on NVIDIA.
The GLU forward AD endpoint computes both outputs. The existing arbitrary
saved-value API remains independent, so time two handwritten launches
against the joint generated launch and keep that out of single-kernel ratios.

## Compiler and caller findings

* VTC dev32 rejects reverse differentiation of the NVIDIA external calls
  `__nv_erff`, `__nv_expf` and `__nv_powf`. This affects generic GELU,
  GELU-and-multiply and GLU. The diagnostics read
  `no reverse derivative for external function ...`. Isolate each with
  `python benchmarks/flaggems/reproduce.py erf`, substituting `exp` or
  `pow`. The native `control` launch passes both FP64 checks. This is a
  missing external AD rule. Native Triton operations are a potential
  caller-side workaround subject to numerical checks.
* FlagGems stores pointwise compiler handles with the grid-balancing flag
  in the key but looks them up without it. The first `materialize(1)`
  on the CUDA configuration raises `KeyError('1_False')`. The caller
  needs matching keys to access the original generated primal.

* After replacing external erf and pow with native operations, the original
  GELU primal still narrowed one input path too early. The BF16 quick backward
  tests failed on 6 of 266 elements (exact) and 7 of 266 (tanh). Reuse one
  FP32 cast in both factors before narrowing. This caller-side adjustment
  passes the unchanged upstream tolerances. To reproduce the original issue,
  change the outer factor back to `0.5 * x` in either JIT function and run
  `python -m pytest --quick tests/test_gelu.py -k backward` in the fork.

* The BF16 device-to-device `test_log1p_backward_matches_aten_rounding`
  found 29,266 differing elements out of 131,072 with a maximum relative
  difference of 0.00776. ATen rounds the sum `1 + x` to BF16 before
  division. VTC differentiates the FP32 sum in the actual primal.
  The upstream bitwise test remains in place. The new
  `test_log1p_backward_fp64` passes on FP16, BF16 and FP32. Run both with
  `python -m pytest --quick tests/test_log1p.py -k 'rounding or fp64'`.
  This is a numerical contract difference, not evidence of a bad AD rule.
* For shape-only linear ATen callbacks, the Jacobian is independent of the
  missing input. Degrees and radians evaluate at the existing cotangent,
  with a fresh disjoint shadow. VTC protects aliased seeds by copying them.
  The rad2deg profile test now checks one gradient fill, one device copy
  and the single generated kernel. The original handwritten callback had
  only one device event. A future optimization could elide the alias copy
  for dead primal reads or provide a write-only shadow contract where the
  compiler can prove complete overwrite.
