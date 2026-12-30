# EquiTriton integration tracker

The [archived IntelLabs source](https://github.com/IntelLabs/EquiTriton/tree/c94411fe522b03c08f3490aaad8651e912bd86b0)
is frozen at `c94411fe522b03c08f3490aaad8651e912bd86b0`. The [fork](https://github.com/vimarsh6739/EquiTriton/tree/vtc)
contains 16 separate kernel integrations through
[`15ac3ba`](https://github.com/vimarsh6739/EquiTriton/commit/15ac3ba10249c7711d54d892171236352de92115).
The [performance study](performance.md) covers subsequent launch
and compiler changes, including updated low-precision checks.
The two gitlinks in this benchmark select exact revisions.

**16 of 16 primals integrated and validated at FP32 and FP64 on CUDA.**
There are 14 nontrivial single-kernel comparisons and two controls. Zero
kernel definitions are blocked on AD. Low-precision configurations and
upstream allclose failures remain visible below. See the [runner guide](README.md)
for commands, measurement boundaries and thresholds.

## Definition inventory

31 launchable `@triton.jit` definitions comprise 16 primals and 15 backwards.
Fourteen pairs have nonconstant outputs and one handwritten Triton backward.
Another pair is constant and one primal has a PyTorch backward. All 16 are
AD targets. No handwritten JVP, fused primal-and-derivative kernel, autotuner
or extra inlined JIT helper was found. The scripts, tests, model, patch,
three notebooks and generated symbolic fragments under `notebooks/` define
no further Triton kernels. Rows count definitions independently of shape,
precision, projection offsets, padding or lists of orders.

Paths below are relative to `src/equitriton/sph_harm/`. For the direct family
the row names specify the single order. The cumulative family writes a
separate output pointer for every nonconstant component through that order.

| Case | File | Primal | Handwritten derivative | Status |
| --- | --- | --- | --- | --- |
| direct-0 | `direct/y_0.py` | `zeroth_order_fwd` | `zeroth_order_bwd` | [Validated](https://github.com/vimarsh6739/EquiTriton/commit/8c65032) |
| direct-1 | `direct/y_1.py` | `first_order_fwd` | `first_order_bwd` | [Validated](https://github.com/vimarsh6739/EquiTriton/commit/8f8418c) |
| direct-2 | `direct/y_2.py` | `second_order_fwd` | `second_order_bwd` | [Validated](https://github.com/vimarsh6739/EquiTriton/commit/a0c348f) |
| direct-3 | `direct/y_3.py` | `third_order_fwd` | `third_order_bwd` | [Validated](https://github.com/vimarsh6739/EquiTriton/commit/2caeec5) |
| direct-4 | `direct/y_4.py` | `fourth_order_fwd` | `fourth_order_bwd` | [Validated](https://github.com/vimarsh6739/EquiTriton/commit/6d94b73) |
| direct-5 | `direct/y_5.py` | `fifth_order_fwd` | `fifth_order_bwd` | [Validated](https://github.com/vimarsh6739/EquiTriton/commit/23b0577) |
| direct-6 | `direct/y_6.py` | `sixth_order_fwd` | `sixth_order_bwd` | [Validated](https://github.com/vimarsh6739/EquiTriton/commit/db37e03) |
| direct-7 | `direct/y_7.py` | `seventh_order_fwd` | `seventh_order_bwd` | [Validated](https://github.com/vimarsh6739/EquiTriton/commit/18682e5) |
| direct-8 | `direct/y_8.py` | `eighth_order_fwd` | `eighth_order_bwd` | [Validated](https://github.com/vimarsh6739/EquiTriton/commit/f07390c) |
| direct-9 | `direct/y_9.py` | `ninth_order_fwd` | `ninth_order_bwd` | [Validated](https://github.com/vimarsh6739/EquiTriton/commit/586c638) |
| direct-10 | `direct/y_10.py` | `tenth_order_fwd` | `tenth_order_bwd` | [Validated](https://github.com/vimarsh6739/EquiTriton/commit/1488e59) |
| fused-2 | `direct/special.py` | `joint_second_order_fwd` | `joint_second_order_bwd` | [Validated](https://github.com/vimarsh6739/EquiTriton/commit/d0439dc) |
| cumulative-1 | `triton_kernels.py` | `_triton_first_order_fwd` | PyTorch in `bindings.py` | [Validated](https://github.com/vimarsh6739/EquiTriton/commit/f1e7a27) |
| cumulative-2 | `triton_kernels.py` | `_triton_second_order_fwd` | `_triton_second_order_bwd` | [Validated](https://github.com/vimarsh6739/EquiTriton/commit/8be0097) |
| cumulative-3 | `triton_kernels.py` | `_triton_third_order_fwd` | `_triton_third_order_bwd` | [Validated](https://github.com/vimarsh6739/EquiTriton/commit/2fcc5af) |
| cumulative-4 | `triton_kernels.py` | `_triton_fourth_order_fwd` | `_triton_fourth_order_bwd` | [Validated](https://github.com/vimarsh6739/EquiTriton/commit/15ac3ba) |

## Scope and integration decisions

- `fused-2` fuses orders 0, 1 and 2 in the forward and has a separate VJP.
  `cumulative-2` uses separate pointers and supplies the constant in Python.
- `direct-0` writes ones without reading coordinates. Its handwritten
  backward is a no-op. `cumulative-1` uses three PyTorch multiplications
  in backward. The latter uses full backward GPU time on both sides.
  Exclude both controls from aggregate kernel comparisons.
- A list of direct orders launches one kernel per order in each direction.
  The fork tests cover unsorted and repeated orders, two simultaneously
  live graphs, nonzero column offsets, guard columns and shared gradients.
  This composite wrapper adds no definitions or independent timing points.
- Every VJP uses `vtc.autodiff`, default combined reverse and
  `fast_math=True`. Packed coordinates are active. Split coordinates use
  `Duplicated` for requested gradients and `Const` for passive inputs.
  All seven nonempty subsets are tested for every cumulative order.
  Projection pointers are write-only and use `DuplicatedNoNeed.from_seed`.
  No computation consumes the primal outputs in backward. There are no
  `saved_output_args`, additional activations or user-managed tape.
- `zeroed_grad_args` applies only to buffers already cleared by the caller.
  Later kernels in a list must add to existing gradients. Fused and split
  raw backward APIs overwrite even a prefilled destination. Tests also
  verify signed, strided and zero cotangents, mask expansion and input
  preservation. Cumulative order two now retains the existing padding mask
  on its context like the other orders.
- The coverage audit checks the syntax trees of all 16 forward definitions.
  For direct orders 4–10 the fork promotes FP16 and BF16 coordinates to
  FP32 after loading them, then rounds at the original stores. The audit
  checks the exact guard and casts along with the order-eight correction
  below. All 15 handwritten backwards are absent in
  the fork. The runner observes each generated launch independently.

## Frozen source discrepancies

### Direct order eight

`direct/y_8.py` sets `VAR11` to y⁷ in both the Triton forward and its
PyTorch mirror, duplicating `VAR12`. The symbolic source in
[`fwd_8.py`](https://github.com/IntelLabs/EquiTriton/blob/c94411fe522b03c08f3490aaad8651e912bd86b0/notebooks/fwd_implementations/fwd_8.py)
specifies y⁸. At (0, −1, 0), column 8 is −4.123105526 in the frozen
forward and +4.123105626 in e3nn. Its exact polynomial error is
√17 (y⁷ − y⁸). The fork forms `VAR15 * VAR15` in place of
`VAR15 * VAR16` in the primal and mirror. The frozen checkout stays intact.

A separate one-hot experiment differentiates the **untouched** primal with
VTC. Relative L2 error against FP64 autograd of the frozen polynomial is
9.20e−8 for VTC and 0.353 for the handwritten backward. That same handwritten
backward agrees with the intended degree-eight derivative to 9.01e−8.
The comparison therefore times the unchanged handwritten VJP against AD
of the corrected primal. The runner records `frozen_y_vs_e3nn`, checks
the frozen primal including its specific defect and checks both VJPs
against e3nn. It permits no other primal hash discrepancy.

### Cumulative orders two through four

The frozen backwards use the `g_2_2` pointer for yz, stored in
`sh_2_3` by the forward, and `g_2_3` for the diagonal term. All-one
seeds hide this exchange. With 131 rows, seed 42 and FP64, the raw VJP
relative L2 errors are 0.821, 0.395 and 0.208 for orders 2, 3 and 4.
Selecting the two channels separately gives 1.388 and 1.404 for every
order. Swapping the two pointer arguments in the **reference caller** gives
1.47e−8 and 2.83e−8. This uses the same handwritten kernel with no device
copy or extra launch. The raw errors remain in `unpermuted_dx_vs_e3nn`.
VTC uses the natural primal output order.

### Bindings and shapes

The frozen direct helper discards the results of `Function.apply`, returning
a detached buffer, which causes 54 upstream backward failures. It also
passes five arguments to a different order-one signature, causing another
24 failures. The fork returns the existing composed autograd operation,
stores offsets and launch parameters per call, supplies the missing
order-one stride and materializes dense coordinates and cotangents.

Frozen cumulative wrappers pass strided columns as flat pointers and fail
to undo padding masks. VTC expands the mask before making dense columns.
The first-order PyTorch control additionally squeezes singleton dimensions.
The runner calls each control's actual backward on its own saved context
and restores singleton dimensions as a view. The raw kernel comparisons
use the dense inputs expected by each kernel.

Reproduce the frozen one-hot probes without timing.

```sh
python benchmarks/equitriton/diagnostics.py reference
```

## CUDA validation

The test host used an RTX 5090, driver 575.57.08, CUDA 12.9, Python 3.13.13,
PyTorch 2.12.0a0+git0d62256, Triton 3.9.0+git5155a9a3, e3nn 0.5.8,
NumPy 2.4.6, VTC 0.1.0.dev35 and enzyme-ad 0.0.10+vtc.315893296.716ea82b7.
The [setup](README.md#setup) records the assembler override. A clean clone
of [the runner commit](https://github.com/vimarsh6739/vtc-bench/commit/68528646d846ea53031c46db5cfb13e5906bb853)
resolved both gitlinks. All 10 CPU protocol tests passed. A fresh Triton
cache gave 96 passing FP32 and FP64 pairs across three input configurations.

| Dtype | Rows | Seed | Pairs passing | Largest VTC relative L2 with dense seeds |
| --- | ---: | ---: | ---: | ---: |
| FP32 | 131 | 42 | 16/16 | 1.16e−6 |
| FP64 | 131 | 42 | 16/16 | 2.37e−7 |
| FP32 | 257 | 6739 | 16/16 | 8.88e−7 |
| FP64 | 257 | 6739 | 16/16 | 1.98e−7 |
| FP32 | 4,099 | 42 | 16/16 | 6.68e−7 |
| FP64 | 4,099 | 42 | 16/16 | 1.95e−7 |
| FP16 | 131 | 42 | 15/16 | 0.00316 |
| BF16 | 131 | 42 | 14/16 | 0.0345 |

At 131 rows, both arms passed all 180 one-hot column checks in each of
FP32 and FP64. The largest relative L2 errors across these individual
VTC gradients were 6.71e−7 and 3.10e−7, respectively. The separate
single-row FP32 check also passed all 16 pairs.

```sh
for dtype in fp32 fp64; do
    python run-benchmark.py equitriton --op all --dtype "$dtype" --rows 131 --seed 42 \
        --check-columns --check-only --report "results/equitriton-$dtype-131.json"
    python run-benchmark.py equitriton --op all --dtype "$dtype" --rows 257 --seed 6739 \
        --check-only --report "results/equitriton-$dtype-257.json"
    python run-benchmark.py equitriton --op all --dtype "$dtype" --rows 4099 --seed 42 \
        --check-only --report "results/equitriton-$dtype-4099.json"
done
python run-benchmark.py equitriton --op all --rows 1 --check-only
```

### Memory and timing checks

NVIDIA Compute Sanitizer 2025.2.1 reported zero errors in both memcheck
and initcheck on the 16 paired FP32 cases and on the 73 fork tests. With
PyTorch's caching allocator disabled, the FP32 results and errors agreed
with the regular run. The following commands assume `compute-sanitizer`
from CUDA 12.9 is on the path.

```sh
unset PATCH_E3NN
for tool in memcheck initcheck; do
    PYTORCH_NO_CUDA_MEMORY_CACHING=1 compute-sanitizer --tool "$tool" \
        --target-processes all --error-exitcode 86 --launch-timeout 120 \
        python run-benchmark.py equitriton --op all --rows 131 --dtype fp32 \
        --check-only --report "results/equitriton-$tool.json"
    (cd equitriton-vtc && PYTORCH_NO_CUDA_MEMORY_CACHING=1 PYTHONPATH=src \
        compute-sanitizer --tool "$tool" --target-processes all --error-exitcode 86 \
        --launch-timeout 120 python -m pytest -q --disable-warnings --tb=short \
        src/equitriton/sph_harm/direct/tests/test_vtc.py \
        src/equitriton/sph_harm/tests/test_vtc_projections.py)
done
```

The shared-GPU timing smoke test captured a single named backward per
Triton pair and a full backward for the PyTorch control. It verified
positive timings, ratios and gradients after graph replay. Reserve
performance conclusions for a dedicated run.

```sh
python run-benchmark.py equitriton --op direct-2
python run-benchmark.py equitriton --op direct-2 --op fused-2 --op cumulative-1 \
    --op cumulative-3 --rows 131 --report results/equitriton-smoke.json
```

### Existing tests and local rounding

The upstream tests and expected-failure marks are unchanged. Run each
checkout in its own process, with the original e3nn implementation.

```sh
unset PATCH_E3NN
(cd equitriton-vtc && PYTHONPATH=src python -m pytest -q \
    src/equitriton/sph_harm/direct/tests/test_vtc.py \
    src/equitriton/sph_harm/tests/test_vtc_projections.py)
(cd equitriton-ref && PYTHONPATH=src python -m pytest -q --disable-warnings --tb=short src/equitriton/sph_harm)
(cd equitriton-vtc && PYTHONPATH=src python -m pytest -q --disable-warnings --tb=short src/equitriton/sph_harm)
python benchmarks/equitriton/diagnostics.py rounding
python benchmarks/equitriton/diagnostics.py rounding --order 7
```

| Checkout | Pass | Fail | XPU skipped | Expected failures | Unexpected passes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen | 161 | 82 | 396 | 156 | 0 |
| Fork, including all 73 new tests passing | 297 | 7 | 396 | 156 | 12 |

The frozen failures include the 78 binding failures above, one FP64
direct-10 primal and three cumulative FP32 backwards. The seven fork
failures below reproduce with the upstream collection order and generator
seed 3125161. The diagnostic prints each offending element beside the
independent FP64 value. A smaller overall error does not imply closer
agreement at every individual coordinate.

| Case and phase | Shape before XYZ | Outside upstream allclose | Relative L2 vs e3nn FP64, kernel / upstream comparator |
| --- | --- | ---: | ---: |
| direct-10 FP64 forward | 256 × 8 × 8 | 2 / 344,064 | 1.52e−7 / 1.29e−14 |
| direct-10 FP32 backward | 128 × 16 | 1 / 6,144 | 7.85e−7 / 8.85e−7 |
| direct-8 FP32 backward | 256 × 8 × 8 | 1 / 49,152 | 3.30e−7 / 3.43e−7 |
| direct-9 FP32 backward | 256 × 8 × 8 | 1 / 49,152 | 4.78e−7 / 5.15e−7 |
| direct-10 FP32 backward | 256 × 8 × 8 | 1 / 49,152 | 7.63e−7 / 8.76e−7 |
| cumulative-4 FP32 backward | 128 × 16 | 1 / 6,144 | 7.33e−8 / 8.10e−8 |
| cumulative-4 FP32 backward | 256 × 8 × 8 | 5 / 49,152 | 7.27e−8 / 8.00e−8 |

The unchanged direct-10 forward matches the FP64 PyTorch mirror exactly
after rounding only its scalar coefficients to Triton's FP32 literals.
The FP32 discrepancies occur under cancellation. For all six affected
tensors the generated result has lower relative L2 error against FP64
than the upstream comparator. Keep these as numerical issues for review.

Isolating order seven changes the upstream generator seed to 316165.
One of 49,152 FP64 coordinates then misses `atol=1e-5, rtol=1e-3`.
At (0.8492205703397526, 0.9096645698568051, 0.7745420326321437), VTC
gives −0.00016684204678085734 for dx and the unrounded mirror gives
−0.0001788924479342313. Quantizing only the coefficients reduces the
relative L2 gradient error from 5.2e−8 to 3.2e−16.

## Remaining gaps and optimization opportunities

### Narrow polynomial arithmetic

At the stated 131-row configuration, FP16 `direct-10` exceeds the
0.003 relative L2 bound on dy (0.003159). BF16 `direct-8` exceeds
0.015 on dz (0.01900). BF16 `direct-10` misses on the forward in
**both** arms and on all three VTC gradient axes, with a maximum dx
error of 0.03445. The handwritten dx and dz also fail. The runner
returns nonzero for these commands and withholds failed ratios.

```sh
python run-benchmark.py equitriton --op all --dtype fp16 --rows 131 --check-only --report results/equitriton-fp16-131.json
python run-benchmark.py equitriton --op all --dtype bf16 --rows 131 --check-only --report results/equitriton-bf16-131.json
python benchmarks/equitriton/diagnostics.py narrow
```

An FP32 gradient destination alone gives the same errors after casting
back. A diagnostic using FP32 arithmetic on exactly the same quantized
inputs and seeds before the final cast lowers every affected axis below
0.00172. Investigate intermediate precision and cancellation. Timed
kernels retain the requested arithmetic. No tolerances were relaxed.
XPU and other GPU architectures remain unvalidated.

### Seed copies and atomic updates

A single program owns each row. Ideally a fresh gradient uses ordinary
stores and the cotangent can remain read-only. The TTIR observations at
131 rows are reproducible from the JSON and this standalone example.

```sh
python benchmarks/equitriton/seed_clear.py
python run-benchmark.py equitriton --op fused-2 --rows 131 --report results/equitriton-fused.json
```

| Probe | Read-only output seed | Seed-clear stores | Atomic adds |
| --- | --- | ---: | ---: |
| Three active packed fields, FP32 | yes | 0 | 0 |
| First field constant, FP32 | no | 3 | 0 |
| Either variant, FP64 | no | 3 | 1 |

- In FP32, `fused-2` retains nine seed clears. The extra private copy
  made by `from_seed` is visible in the graph trace. Fully active direct
  orders avoid the clears. The three-field probe isolates a constant
  first projection as sufficient to lose the packed read-only proof.
  This is a possible compiler rewrite, separate from the raw kernel time.
- In FP64, all 15 nonconstant kernels retain three atomic updates despite
  disjoint rows. Direct orders 1–10 also retain 2ℓ+1 clears and `fused-2`
  retains nine. Split outputs retain none. Extending single-writer and
  seed analysis beyond their current coverage is a compiler opportunity.
  The standalone probe checks gradients and seed preservation.
- For every packed case, the upstream `calculate_lastdim_num_blocks`
  returns the number of rows, ignoring block size. Both arms launch 4,099
  programs for 4,099 rows at block size 64 where 65 would cover the data.
  This is caller-side scheduling overhead. Preserve both grids for the
  current comparison and evaluate a paired change separately.

No compiler modifications, tuning sweeps or new autotune settings were used.
