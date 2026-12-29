# EquiTriton integration tracker

The [archived IntelLabs source](https://github.com/IntelLabs/EquiTriton/tree/c94411fe522b03c08f3490aaad8651e912bd86b0)
is frozen at `c94411fe522b03c08f3490aaad8651e912bd86b0`. Work proceeds on
[the fork's vtc branch](https://github.com/vimarsh6739/EquiTriton/tree/vtc).
The two gitlinks in this benchmark select exact revisions.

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
| direct-3 | `direct/y_3.py` | `third_order_fwd` | `third_order_bwd` | Pending |
| direct-4 | `direct/y_4.py` | `fourth_order_fwd` | `fourth_order_bwd` | Pending |
| direct-5 | `direct/y_5.py` | `fifth_order_fwd` | `fifth_order_bwd` | Pending |
| direct-6 | `direct/y_6.py` | `sixth_order_fwd` | `sixth_order_bwd` | Pending |
| direct-7 | `direct/y_7.py` | `seventh_order_fwd` | `seventh_order_bwd` | Pending |
| direct-8 | `direct/y_8.py` | `eighth_order_fwd` | `eighth_order_bwd` | Pending |
| direct-9 | `direct/y_9.py` | `ninth_order_fwd` | `ninth_order_bwd` | Pending |
| direct-10 | `direct/y_10.py` | `tenth_order_fwd` | `tenth_order_bwd` | Pending |
| fused-2 | `direct/special.py` | `joint_second_order_fwd` | `joint_second_order_bwd` | Pending |
| cumulative-1 | `triton_kernels.py` | `_triton_first_order_fwd` | PyTorch in `bindings.py` | Pending |
| cumulative-2 | `triton_kernels.py` | `_triton_second_order_fwd` | `_triton_second_order_bwd` | Pending |
| cumulative-3 | `triton_kernels.py` | `_triton_third_order_fwd` | `_triton_third_order_bwd` | Pending |
| cumulative-4 | `triton_kernels.py` | `_triton_fourth_order_fwd` | `_triton_fourth_order_bwd` | Pending |

## Comparison boundaries and initial findings

- `fused-2` fuses orders 0, 1 and 2 in the **forward**. A separate kernel
  computes its VJP. It differs from `cumulative-2` in storage layout and
  the handling of the constant component.
- `direct-0` writes ones without reading coordinates. Its no-op backward
  makes it useful for checking zero and accumulation semantics only.
  `cumulative-1` uses three PyTorch multiplications in backward. Neither
  should enter aggregate handwritten Triton comparisons.
- `TritonSphericalHarmonic.apply` on a list launches a direct kernel per
  order in each direction. Backward must preserve the incoming seed and
  sum into the same coordinate buffer. Test this composition separately.
- The direct grid helper returns the number of rows, ignoring block size.
  Keep the original grid on both sides. Examine its scheduling cost later.

## Upstream discrepancies and controls

The unmodified spherical harmonic suite on CUDA with e3nn 0.5.8, Torch
2.12.0a0+git0d62256 and Triton 3.9.0+git5155a9a3 gave 161 passes, 82
failures, 156 expected failures and 396 XPU skips. Keep the original
assertions and low-precision marks. Run from either checkout with
`PYTHONPATH=src python -m pytest -q src/equitriton/sph_harm`.

- The direct convenience function discards every `apply` result and
  returns a detached leaf, leaving zero coordinate gradients in 54 tests.
  Its mismatched first-order signature causes another 24 failures. The
  fork returns the composed autograd call, carries offsets on each context
  instead of the class, and handles strided seeds and optional arguments.
  The remaining failures were one direct-10 forward and three cumulative
  FP32 backwards. Unit seeds conceal the channel error below.
- In `_triton_{second,third,fourth}_order_bwd`, the `g_2_2` pointer feeds
  the yz term while the primal stores that term in `sh_2_3`. The pointer
  for `g_2_3` feeds the diagonal term. For 131 points and nonuniform seeds
  the three raw FP64 VJPs had relative L2 errors of 0.76, 0.40 and 0.22
  against e3nn. Routing the two pointers in the opposite order reduced
  all three to about 2.5e-8. The public wrapper also passes noncontiguous
  column views as flat buffers and fails to undo the forward mask.
- In `direct/y_8.py`, both the PyTorch and Triton forward set `VAR11`
  to y⁷, duplicating `VAR12`. The notebook fragment
  `notebooks/fwd_implementations/fwd_8.py` specifies y⁸. This changes
  projection 8, including its sign at (0, −1, 0). The handwritten VJP
  agrees with the degree-eight polynomial. Treat this as a source error.
