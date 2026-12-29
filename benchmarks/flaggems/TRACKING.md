# FlagGems kernel inventory

Reference [flagos-ai/FlagGems at eac28f879](https://github.com/flagos-ai/FlagGems/tree/eac28f87909f6412523c8d78fed3888f9e035b56).
The two submodules share [the fork](https://github.com/vimarsh6739/FlagGems/tree/vtc).
Changes are staged on [integrate/flaggems](https://github.com/vimarsh6739/vtc-bench/tree/integrate/flaggems).
The compiler baseline is [VTC dev32](https://github.com/EnzymeAD/vtc/tree/4285e412ddd5d7c96813331fc5f243e957b9c423).

## Review in progress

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
| ops/glu.py · glu_kernel | glu_backward_kernel | Two views of a packed input | Scheduled |
| ops/glu.py · glu_kernel | ops/glu_jvp.py · _glu_jvp_kernel | Forward AD. Handwritten ATen helper consumes the saved output and returns only its tangent | Check equivalence |
| ops/glu.py · glu_backward_kernel | ops/glu_backward_jvp.py · _glu_bwd_jvp_kernel | Higher order rule. Upstream tests supply independent saved gradient values | Separate contract |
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
