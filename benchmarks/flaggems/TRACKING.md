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
will be counted separately. A source match still needs a launch and numerical
checks before it counts as validated.

| Primal | Handwritten derivative | Scope | Progress |
| --- | --- | --- | --- |
| fused/swiglu.py · swiglu_kernel | dswiglu_kernel | One packed input and one output | Scheduled |
| fused/geglu.py · geglu_kernel | dgeglu_kernel | Tanh GELU variant | Scheduled |
| fused/reglu.py · reglu_kernel | dreglu_kernel | Autotuned ReLU gate | Scheduled |
| ops/glu.py · glu_kernel | glu_backward_kernel | Two views of a packed input | Scheduled |
| ops/glu.py · glu_kernel | ops/glu_jvp.py · _glu_jvp_kernel | Forward AD. Handwritten ATen helper consumes the saved output and returns only its tangent | Check equivalence |
| ops/glu.py · glu_backward_kernel | ops/glu_backward_jvp.py · _glu_bwd_jvp_kernel | Higher order rule. Upstream tests supply independent saved gradient values | Separate contract |
| fused/outer.py · _outer_dense | Two calls to mv | Multi-launch handwritten VJP | Separate comparison |

The host has RTX 5090 GPUs. The upstream import reports no device-specific
specialization for this model. Check the actual dispatch before including a
vendor implementation. Compiler work and performance tuning are out of scope.
