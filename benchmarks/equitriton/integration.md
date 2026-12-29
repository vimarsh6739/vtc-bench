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
| direct-0 | `direct/y_0.py` | `zeroth_order_fwd` | `zeroth_order_bwd` | Pending |
| direct-1 | `direct/y_1.py` | `first_order_fwd` | `first_order_bwd` | Pending |
| direct-2 | `direct/y_2.py` | `second_order_fwd` | `second_order_bwd` | Pending |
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
- Investigate upstream wrapper argument counts, disconnected autograd
  outputs, class-level metadata shared between calls, noncontiguous seeds
  and padded nodes. Check apparent swapped second-order seed channels
  in cumulative 2–4 with nonuniform and one-hot cotangents.
- The direct grid helper returns the number of rows, ignoring block size.
  Keep the original grid on both sides. Examine its scheduling cost later.
