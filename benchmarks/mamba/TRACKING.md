# Mamba Triton coverage

The reference is [state-spaces/mamba at e9594ce](https://github.com/state-spaces/mamba/tree/e9594ce1c732d97440f0332fdc43170a2294dbfa).
The [implementation branch](https://github.com/vimarsh6739/mamba/tree/vtc)
starts at that commit. The inventory counts definitions in the entire tree,
including unused code and both branches of version tests. Files in the
tables are relative to `mamba_ssm/ops/triton/`.

There are **50 launchable definitions**. Twelve training primals have
handwritten derivative work, 33 kernels perform backward work, and five
other primals have no standalone derivative to replace. Eight more JIT
definitions are device helpers. There are no handwritten Triton JVPs.
Tiles, dtypes, optional inputs, fused recomputation and alternate call
sites do not add definitions. Mamba-1's CUDA selective scan, CuTe step
and TileLang MIMO are separate languages. The Triton stages they use
are included below.

## Checks in progress

Eleven training primals are pinned. The SISO candidate passed four
BF16 pairs and eight quadratic oracle tests. At 128×64 head dimensions,
the maximum relative L2 across outputs and gradients was 0.00366
upstream and 0.00360 for VTC. The upstream batched test also completed.
The frozen upstream training tests ran in dense and packed modes.
Their 95th percentile relative angle-gradient errors were 22.2%
and 24.4%. Upstream has disabled the corresponding assertions.
On head zero of the first 2,345-token sequence, the frozen composed
angle-gradient error was 3.85% relative L2 against FP64. At their
actual interface, the isolated SISO and angle pullbacks had at most
0.434% and 0.165% error, respectively. The first packed sequence
gave 4.53% composed error with 0.410% and 0.170% isolated errors on
the original. On the fork the full 18,788-token packed test
completed with a 23.9% angle-gradient 95th percentile. For that
same sequence and head VTC had 0.463% and 0.164% isolated errors
and 3.01% composed angle-gradient error. Both composite results
exceed the BF16 limit. The final batched run and clean checkout
matrix are pending.

All 12 representative pairs passed with the training phase and seed
43, including two untimed replays of the actual measurement path.
The candidate's 24 wrapper tests passed with a launch observer. All
six composed SSD cases used the five generated pullbacks. SISO used
both the generated angle scan and recurrent pullbacks. The test
rejects unexpected launches, including unconverted private helpers.

All 25 FP32 pairs passed with normal autotuning. The initial 24 BF16
and 21 FP16 pairs passed with deterministic configuration selection.
We isolated a long CUDA 12.9 assembler stall in the narrow gated scan.
Promoting the already rounded dot operands during replay allowed the
standalone FP16 check to finish. All four small controls in the
[standalone reproducer](scan_assembler.py) pass against FP64. Both
scan configurations passed with normal autotuning in FP16 and BF16.
On the gated path the worst relative L2 was 0.000223 for FP16 and
0.00175 for BF16. The six wrapper tests also exercise the BMM VJP,
packed sequences and deterministic reduction.

The six composed SSD tests also passed with normal autotuning.
Both arms passed the 35 upstream determinism tests and the three
generation tests. The SISO and MIMO module tests passed on both
trees, including packed sequences and finite gradients. See the
[large TileLang smoke-test limitation](#tilelang-mimo-shared-memory).

## Training primals

| ID | Source | Triton definition | Status | Scope and original derivative |
| --- | --- | --- | --- | --- |
| swiglu | k_activations.py | `_swiglu_fwd_kernel` | [FP64 checked](https://github.com/vimarsh6739/mamba/commit/1a8b1d8) | Split XY, optional recomputation and preallocated destinations |
| gated-norm | layernorm_gated.py | `_layer_norm_fwd_1pass_kernel` | [FP64 checked](https://github.com/vimarsh6739/mamba/commit/f78dfee) | Grouped LN or RMS, gate either side, weight and bias reductions |
| layer-norm | layer_norm.py | `_layer_norm_fwd_1pass_kernel` | [FP64 checked](https://github.com/vimarsh6739/mamba/commit/1c5cbc1) | Residual, dropout, parallel branch, affine reduction and optional recomputation |
| bmm | ssd_bmm.py | `_bmm_chunk_fwd_kernel` | [FP64 checked](https://github.com/vimarsh6739/mamba/commit/60dec38df) | One invocation per active factor with optional accumulated residual |
| state-passing | ssd_state_passing.py | `_state_passing_fwd_kernel` | [FP64 checked](https://github.com/vimarsh6739/mamba/commit/5a42a0aa9) | Recurrent scan, two outputs, block reduction and optional state conversion |
| chunk-cumsum | ssd_chunk_state.py | `_chunk_cumsum_fwd_kernel` | [FP64 checked](https://github.com/vimarsh6739/mamba/commit/2c1e86653) | Two outputs. SSD supplies a cotangent after reversing the prefix sum |
| chunk-state | ssd_chunk_state.py | `_chunk_state_fwd_kernel` | [FP64 checked](https://github.com/vimarsh6739/mamba/commit/081cf2f5f) | Separate x and B kernels and an alternative stable decay reduction |
| chunk-scan | ssd_chunk_scan.py | `_chunk_scan_fwd_kernel` | [FP64 checked](https://github.com/vimarsh6739/mamba/commit/391ca47e4) | Multiple kernels for one scan. CB is a separate BMM primal |
| angle-dt | mamba3/angle_dt.py | `angle_dt_fwd_kernel` | [FP64 checked](https://github.com/vimarsh6739/mamba/commit/3fec434a9) | Packed or dense rotary angles, PTX tanh, recurrent prefix sum and optional final state |
| segsum | mamba3/mamba3_mimo_utils.py | `dacs_segsum_kernel` | [FP64 checked](https://github.com/vimarsh6739/mamba/commit/c921fd473) | Three log outputs. Two backward launches include exponentiation from the consumer |
| segsum-varlen | mamba3/mamba3_mimo_utils.py | `dacs_segsum_kernel_varlen` | [FP64 checked](https://github.com/vimarsh6739/mamba/commit/deaf51b10) | Distinct packed-sequence indexing and two backward launches |
| siso | mamba3/mamba3_siso_fwd.py | `mamba3_siso_fwd_kernel` | Pending | Recurrent SISO with rotary PTX, state I/O, grouped Q/K and several specialized reverse passes |

## Handwritten reverse definitions

The ID refers to the training primal above. Shared work and alternatives
are counted once. These are mappings, not additional training targets.

| ID | Source | Triton definition | Work |
| --- | --- | --- | --- |
| swiglu | k_activations.py | `_swiglu_bwd_kernel` | XY, optionally also output |
| gated-norm | layernorm_gated.py | `_layer_norm_bwd_kernel` | Activation, affine partials, gate and optional output |
| layer-norm | layer_norm.py | `_layer_norm_bwd_kernel` | Activation, affine partials, residual and dropout |
| bmm | ssd_bmm.py | `_bmm_chunk_bwd_kernel` | One side of product |
| state-passing | ssd_state_passing.py | `_state_passing_bwd_kernel` | Reverse recurrence and decay partials |
| chunk-cumsum | ssd_chunk_state.py | `_chunk_cumsum_bwd_kernel` | Step, rate, bias after external prefix pullback |
| chunk-state | ssd_chunk_state.py | `_chunk_state_bwd_dx_kernel` | x, dt and decay |
| chunk-state | ssd_chunk_state.py | `_chunk_state_bwd_db_kernel` | B and optional decay |
| chunk-state | ssd_chunk_state.py | `_chunk_state_bwd_ddAcs_stable_kernel` | Stable decay alternative |
| chunk-scan | ssd_chunk_scan.py | `_chunk_scan_bwd_dz_kernel` | Gate, D, ungated seed, optional recomputation |
| chunk-scan | ssd_chunk_scan.py | `_chunk_scan_bwd_dstates_kernel` | Previous states |
| chunk-scan | ssd_chunk_scan.py | `_chunk_scan_bwd_dc_kernel` | C and optional decay |
| chunk-scan | ssd_chunk_scan.py | `_chunk_scan_bwd_dx_kernel` | x and dt |
| chunk-scan | ssd_chunk_scan.py | `_chunk_scan_bwd_dcb_kernel` | CB and optional decay |
| chunk-scan | ssd_chunk_scan.py | `_chunk_scan_bwd_ddAcs_unstable_kernel` | Decay and skip via output identity |
| chunk-scan | ssd_chunk_scan.py | `_chunk_scan_bwd_ddAcs_stable_kernel_old` | Earlier stable alternative |
| chunk-scan | ssd_chunk_scan.py | `_chunk_scan_bwd_ddAcs_stable_kernel` | Stable within-chunk decay |
| chunk-scan | ssd_chunk_scan.py | `_chunk_scan_bwd_ddAcs_prev_kernel` | Previous-state decay alternative |
| chunk-scan + chunk-state | ssd_combined.py | `_chunk_scan_chunk_state_bwd_dx_kernel` | Shared x, dt and D for fused SSD |
| angle-dt | mamba3/angle_dt.py | `angle_dt_bwd_kernel` | Angle, time and initial state |
| segsum | mamba3/mamba3_mimo_utils.py | `bwd_dadt_cumsum_fused_kernel` | Prefix and suffix |
| segsum | mamba3/mamba3_mimo_utils.py | `bwd_segsum_dadt_kernel` | Segment matrix |
| segsum-varlen | mamba3/mamba3_mimo_utils.py | `bwd_dadt_cumsum_fused_kernel_varlen` | Packed prefix and suffix |
| segsum-varlen | mamba3/mamba3_mimo_utils.py | `bwd_segsum_dadt_kernel_varlen` | Packed segment matrix |
| MIMO | mamba3/mamba3_mimo_utils.py | `bwd_dtrap_ddt_kernel` | Trapezoid scheduling from non-Triton MIMO computation |
| MIMO | mamba3/mamba3_mimo_utils.py | `bwd_dtrap_ddt_kernel_varlen` | Packed equivalent, no matching Triton training primal |
| siso | mamba3/mamba3_siso_bwd.py | `mamba3_siso_bwd_kernel_dzdo` | Gate and ungated output seed |
| siso | mamba3/mamba3_siso_bwd.py | `mamba3_siso_bwd_kernel_dqkv` | Main reverse scan |
| siso | mamba3/mamba3_siso_bwd.py | `mamba3_siso_bwd_kernel_rotary_bias_angles` | Rotary and angles |
| siso | mamba3/mamba3_siso_bwd.py | `mamba3_siso_bwd_kernel_dk_state_post` | Key state |
| siso | mamba3/mamba3_siso_bwd.py | `mamba3_siso_bwd_kernel_ddt_dtrap_dinput_states` | Time, trapezoid and initial states |
| MIMO | mamba3/grouped_head_reduction.py | `_reduce_grouped_qk_grads_and_bias_partial_kernel` | Grouped Q/K and bias partials |
| MIMO | mamba3/grouped_head_reduction.py | `_finalize_qk_bias_kernel` | Final bias reduction |

## Other launchable definitions

| ID | Source | Triton definition | Why there is no paired backward |
| --- | --- | --- | --- |
| update | selective_state_update.py | `_selective_scan_update_kernel` | Decode mutates the state cache |
| rotary-step | mamba3/mamba3_mimo_rotary_step.py | `rotary_qk_inference_kernel` | Inference rotary step |
| siso-step | mamba3/mamba3_siso_step.py | `mamba3_siso_step_kernel` | Single-token decoding |
| varlen-state | ssd_chunk_state.py | `_chunk_state_varlen_kernel` | Combined SSD explicitly rejects backward with return_varlen_states |
| scan-wip | ssd_chunk_scan.py | `_chunk_scan_fwd_kernel_wip` | Experimental helper has no training caller or backward |

## Device helpers

| ID | Source | Triton definition | Use |
| --- | --- | --- | --- |
| legacy | softplus.py | `softplus` | Version-guarded implementation |
| current | softplus.py | `softplus` | Other branch of the same guard |
| rotary | mamba3/utils.py | `cos_approx` | Inline PTX |
| rotary | mamba3/utils.py | `sin_approx` | Inline PTX |
| angle | mamba3/utils.py | `tanh_approx` | Inline PTX |
| angle | mamba3/utils.py | `sech2_approx` | Backward helper |
| gate | mamba3/utils.py | `sigmoid_approx` | Builtin sigmoid |
| gate | mamba3/utils.py | `silu` | SiLU expression |

## Validation and integration notes

The signature audit compares non-private module functions and
methods of non-private classes, including constructors, directly
defined under `mamba_ssm`. It excludes JIT definitions. All 203
original Python signatures are present, including the
[BMM initialization hook](https://github.com/vimarsh6739/mamba/commit/92fed802c).
Two private Python launchers changed. LayerNorm's `_layer_norm_bwd`
now takes the actual residual and secondary input in place of
presence flags and the original dtype hint. The state-passing VJP
needs unshifted chunk inputs, as described below.

- **SwiGLU** uses the original forward autotuner. Plain reverse borrows the
  seed. The optional recomputation path copies the seed into the supplied
  output layout. Strided packed destinations, repeated backward and zero
  gradients passed FP64 checks in FP32, FP16 and BF16.
- **Gated norm** binds the two pointer-presence heuristics explicitly for
  reverse. Existing FP32 mean and reciprocal standard deviation are passive
  saved outputs. Shared affine gradients accumulate in FP32. The upstream
  suite passed 40 cases with 24 upstream skips. Three extra FP64 checks
  cover padded recomputation, both gate orders and saved-statistic integrity.
- **LayerNorm** passes the three pointer heuristics directly at both
  launch sites to put the existing autotuner directly over the JIT
  function. Its normal forward uses zero affine row stride. Autograd retains the input, optional
  residual and second input by reference in place of the accumulated
  residual. This can keep more input storage alive. It reuses forward
  RNG seeds, mean and reciprocal standard deviation. Tests cover parallel
  outputs, prenorm residual seeds, mixed precision, row scaling, masks
  and the linear wrapper's recomputation. Row scale stays passive.
- **Chunk BMM** keeps the one-factor SSD call, optionally accumulating
  into a copy of the FP32 residual. The second configuration computes
  both factors together. Tests use a masked K tail, grouped sequence
  masks, two views of one allocation, transpose, and padded destinations.
- **State passing** specializes only the chunk count. The standalone
  autograd wrapper holds references to the original chunk inputs and
  optional initial state in place of the shifted output. Combined SSD
  uses the unshifted values already computed in its backward. The
  private launcher is now `_state_passing_vjp`. The public
  `state_passing` interface and forward arithmetic are unchanged.
  Both final and shifted outputs receive seeds. FP64 checks cover no
  initial state, nonzero initial state, and packed resets.
- **Chunk cumsum** returns both FP32 outputs. The benchmark supplies
  nonuniform cotangents to both. Only the handwritten worker runs a
  separate reverse prefix sum, included in full GPU time. Compare
  `gpu_step` here. The SSD helper also accepts pre-scanned seeds. For
  that entry a constexpr switch stops the same primal just before
  `tl.cumsum`. Deterministic mode expands the small per-head parameters
  across chunks and reduces their independent gradients in fixed order.
  `strong_zero=True` prevents a masked `0 * exp(100)` from producing
  NaN in softplus reverse. Tests cover exact clamp endpoints, the linear
  branch, both seed conventions and destination padding.
- **Chunk state** differentiates the original forward together for B, x,
  time steps and prefix decay. The same grid and autotune candidates
  are used. The chunk size is now constexpr and the K loop goes to that
  bound. Existing masks zero all padding, including extra iterations
  in the tail. The public wrapper has no sequence IDs. A separate raw
  VJP test covers packed resets. Full and short final chunks passed
  against the FP64 contraction with nonuniform cotangents.
- **Chunk scan** measures CB as its own input. Both workers return
  gradients for CB, x, step, log prefix, C and previous states, plus
  skip and gate when present. The reference follows `ChunkScanFn`
  through five reverse launches, stopping before BMM. The public
  wrapper on the fork composes the generated scan and BMM. Only
  reverse uses full static chunk/state bounds, with original causal
  and tail masks. For an FP32 gate it consumes the existing pre-gate
  output. Narrower saved values cannot replace the FP32 accumulator
  and use recomputation. Tests cover both wrapper paths and a packed
  partial chunk with a per-head skip. Most of the 32 upstream kernel
  determinism tests call individual legacy SSD helpers. The three
  Mamba2 model tests exercise the full generated path.
- **Rotary angle × dt** keeps the original PTX tanh for forward. Only
  reverse uses libdevice tanh. A constexpr upper bound on chunk count
  avoids the same scratch-offset failure as the scaled contraction.
  Packed programs retain their per-sequence mask. This can do excess
  work on short sequences. The backward API receives only an initial
  state presence flag. The additive offset and modulo have an
  offset-independent VJP, so we pass a zero starting angle. Tests
  include nonzero initial angles, both terminal seed modes, packed
  resets, partial chunks and noncontiguous tensors. In a 2×149×3×13
  FP32 check, the upstream approximate tanh differed from FP64 by up
  to 7.6e−6. Sampling the PTX instruction separately reduced the max
  error of the scan itself to 7.6e−7. The runner checks full FP64
  tanh and all cotangents with its usual thresholds.
- **Dense segment sums** has two contracts. The raw VJP seeds the three
  clipped logs, including signed test inputs and a partial tail. The
  paired benchmark follows MIMO and seeds the exponentials, with the
  segment matrix in key-by-query order. The Python API supplies only
  saved logs. On nonpositive decay inputs each sum S is linear, so
  `S(x+u) = saved + S(u)`. The original kernel runs on the zero offset
  u and VTC differentiates the scans and the consumer exp. At that point
  the sum is exactly the supplied log and `vtc.saved_value` can reuse it.
  No extra forward state is saved. The dense primal now broadcasts its
  masked vector load in place of a redundant unmasked matrix load that
  could read past a partial chunk. The paired API requires aligned
  lengths. Both upstream functions return true under explicit assertions.
  The frozen exp kernels reject FP16/BF16 operands. These cases use FP32.
- **Packed segment sums** use the same seed contract and the separate
  variable-length primal. Sequence offsets and both chunk maps are
  passive. Raw and consumer tests cover inactive slots, partial chunks
  and lengths divisible by the chunk size. The paired cases check both
  unaligned and aligned boundaries. Both embedded upstream validation
  functions returned true. This path uses eager replay because both
  original mapping functions read device offsets on the host.
- **SISO in progress** passed four BF16 comparison cases with a
  token-by-token FP64 oracle and eight fork tests with a separate
  quadratic FP64 oracle. Large upstream shapes are under test before
  moving the pin. The largest configuration exercises 128-wide query
  and key inputs, 64-wide values and 64-token chunks.
- **State-passing determinism** now has a [separate regression](https://github.com/vimarsh6739/mamba/commit/da25adac0).
  Repeated VJPs at width 1024 showed a 5.96e−8 change in the log
  decay gradient. Deterministic mode gives feature blocks independent
  copies of the decay and sums their FP32 gradients. The width-4099
  test checks exact repeats plus both seeds against FP64.
- **Gated-norm determinism** uses a [per-row layout](https://github.com/vimarsh6739/mamba/commit/d670539bc)
  for the two shared affine inputs only in deterministic mode.
  Without it, repeated 4096×128 FP32 weight gradients varied by up
  to 3.53e−5. Both gate placements and grouped normalization now
  check exact repeated derivatives. The upstream file passes 40
  tests and skips 24 on this device.
- **Chunk-state mixed precision** uses [indexed loads](https://github.com/vimarsh6739/mamba/commit/f7e617ec4)
  to keep FP32 accumulators for BF16 inputs. In deterministic mode B
  is repeated across feature tiles and heads in a group, x across
  state tiles, and the scalar sequences across all output tiles.
  There is no extra history. The cost is temporary input and gradient
  memory for the maximum tile count in the existing autotune space.
  FP64 checks cover an 80×80 state, a partial chunk and exact repeats.
- **Chunk-scan mixed precision** uses the same [indexed loads](https://github.com/vimarsh6739/mamba/commit/7b1b3dc2f).
  The long contraction now explicitly respects the input state stride
  when advancing K. A 256-step BF16 reproducer compiles. CB and C
  share groups, x and previous states feed multiple query tiles, and
  the scalar skip can span the entire grid. Deterministic mode
  separates these contributions before reduction. The packed BF16
  test checks FP32 accumulation and bitwise repeats.
- **BMM determinism** uses [one accumulator per shared tile](https://github.com/vimarsh6739/mamba/commit/79cb8b47c).
  Only the first tile receives an existing residual. The grouped
  128-wide case covers one-sided and two-sided gradients, residual
  addition and exact repeats. The default mode keeps the original
  layout.
- **Parallel LayerNorm determinism** uses [per-row affine copies](https://github.com/vimarsh6739/mamba/commit/b93efec5d)
  for both branches. Repeating a 321×256 pullback showed differences
  of up to 4.96e−5 in shared parameter adjoints. The same inputs now
  give exact repeats. Both modes pass 12 fork cases covering plain,
  parallel, dropout, row scaling, linear recomputation and FP16 input
  with FP32 residual.
- **Composed SSD** uses [five generated VJPs](https://github.com/vimarsh6739/mamba/commit/9a268ca62)
  in Mamba2, recomputing the four inputs to the final scan as in
  upstream. It adds contributions from the scan, state, product
  and step kernels in FP32 and fills the caller's possibly padded
  buffers. The combined launch is outside the single-kernel timings.
  Six tests passed against the FP64 token recurrence with deterministic
  configuration selection. The three model tests also passed with
  the normal autotuner.
- **Mamba2 split convolution** now [routes the two generated results](https://github.com/vimarsh6739/mamba/commit/59ac8f308)
  to the projection input. This matters when the Mamba block has a
  separate SwiGLU branch. Four FP64 tests cover the presence and
  absence of both RMSNorm and the projection, including nonuniform
  output and terminal-state seeds. They use the optional convolution
  extension and stay outside the single-kernel comparisons.

## Compiler observations

**Gated chunk scan assembly.** A narrow gated reverse should either
assemble or be rejected for excess shared memory.
On sm_120 with 64 tokens and a 128×256×64 tile, CUDA 12.9.86 ptxas
spent over 12 minutes on FP16 and over 15 minutes on BF16 before we
interrupted these candidates. A standalone example with two masked
products, a skip and a gate timed out in ptxas after five minutes.
Assembling the extracted BF16 PTX directly with the vendor tool
also timed out at five minutes. CUDA 13.5.37 ptxas assembled that PTX
in 140 seconds with a 30,328-byte thread stack. That toolchain is
unsuitable for measurements on this driver. Even a small SwiGLU
launch failed to load its CUDA 13 binary.

Triton's metadata before assembly showed 147,456 bytes of shared
memory for the large VJP. The RTX 5090 limit is 101,376 bytes per
block. Rejecting it earlier could help cold compilation, but another
tile with only 49,152 bytes of shared memory reached a similar stall.
Using IEEE products only when the time axis fits one K tile did not
resolve the entire search. For 64 tokens the two-tile 64×256×32 BF16
candidate still had 2,177 divisions in its PTX and spent eight minutes
in ptxas before interruption.

Keeping the pre-gate result in FP32 also left the code expansion
intact. The fork keeps the original saved tensor types and the entire
autotune search. No pruning hook or assembler override was added.

The [caller workaround](https://github.com/vimarsh6739/mamba/commit/1dbbfabd9)
affects only the generated replay of gated FP16 and BF16 scans.
It promotes the operands of both dot products to
IEEE FP32 **after** all original casts, including the rounded scaled
CB and the conversion of the previous state to the C dtype. A narrow
product fits the FP32 mantissa. The accumulation order can differ.
The original forward still uses both narrow dots. The 128×256×64
FP16 reverse then emitted 257 division instructions instead of 3,713.
The cost is additional scalar FP32 work and shared memory. Investigate
mixed-precision transpose products and repeated evaluation of the
gate in the generated contraction. This needs a compiler solution
that also retains tensor-core lowering.

The reproducer imports no Mamba code. The small controls compare
all eight active gradients against FP64. With `--promote` the default tile
assembled and Triton reported `OutOfResources` for its 278,528-byte
shared memory requirement. This is expected on this card. The real
operator can continue with smaller tiles.

```sh
export TRITON_PTXAS_PATH=/usr/local/cuda-12.9/bin/ptxas
export TRITON_F32_DEFAULT=ieee NVIDIA_TF32_OVERRIDE=0
timeout 300s python benchmarks/mamba/scan_assembler.py
timeout 300s python benchmarks/mamba/scan_assembler.py --promote
python benchmarks/mamba/scan_assembler.py --small
python benchmarks/mamba/scan_assembler.py --small --bf16
python benchmarks/mamba/scan_assembler.py --small --promote
python benchmarks/mamba/scan_assembler.py --small --bf16 --promote
python run-benchmark.py mamba --op chunk-scan --dtype fp16 --config all --check-only
python run-benchmark.py mamba --op chunk-scan --dtype bf16 --config all --check-only
```

**Loop-carried pointers in chunk state and chunk scan.** With BF16
inputs and FP32 gradient accumulators, VTC dev35 reports
`unexpected use of an FP32 gradient pointer` at an `scf.for`
with a tensor of pointers in its iteration arguments. This also
happens in an isolated BF16 matrix product with one active input.
Addressing the tiles with `base + k * stride` keeps the pointers out
of the loop arguments. The indexed version passes the same independent
FP64 check. This is a limitation of the gradient-widening rewrite.
The model reproducer uses the 256-step chunk in Mamba2.

```sh
python benchmarks/mamba/loop_pointer.py            # expected compilation error
python benchmarks/mamba/loop_pointer.py --indexed  # passes
```

**Active inline PTX, Mamba-3 angle and SISO.** VTC dev35 on sm_120
reports `could not compute the adjoint` for `tt.elementwise_inline_asm`
with each of `tanh.approx.f32`, `sin.approx.f32` and `cos.approx.f32`.
These are unsupported AD operations. The corresponding math builtins
differentiate and pass FP64 forward and reverse checks on the same inputs.
These commands require VTC and CUDA but do not import Mamba.

```sh
for fn in tanh sin cos; do
  python benchmarks/mamba/inline_ptx.py "$fn"  # expected compilation error
  python benchmarks/mamba/inline_ptx.py "$fn" --builtin
done
```

**Aliased operands of a runtime-sized dot loop.** The first one-sided
BMM binding reused A as an inert value for B, since the derivative with
respect to B is independent of B. With a 64×64 FP32 tile, K=48, a 32-wide
inner tile, four warps and two stages, VTC dev35 fails with
`'memref.alloc' op Triton tape exceeds the scratch offset range`.
This is consistent with losing immutable-load replay for aliased storage
and needing a bound on a dynamic loop. The same launch on a disjoint
clone passes FP64. The integration gives the otherwise unneeded B its
own storage. A compiler opportunity is to prove both operands read-only
or avoid saving the passive operand when the pointers alias.

```sh
python benchmarks/mamba/alias_dot.py             # expected compilation error
python benchmarks/mamba/alias_dot.py --disjoint  # passes
```

**State passing with runtime trip count.** A five-step FP32 loop on
128 features fails with `'memref.alloc' op cannot prove a constant upper
bound for Triton tape length`. The number of chunks is known from the
input shape. Marking it `tl.constexpr` bounds compiler scratch at the cost of
specialization per count. A generic bound or use of already materialized
states in the recurrence would avoid this restriction. No caller tape.

```sh
python benchmarks/mamba/recurrence.py          # expected compilation error
python benchmarks/mamba/recurrence.py --fixed  # passes
```

**Active scaling in a masked contraction.** The unmodified chunk-state
loop fails at compile time with `'memref.alloc' op Triton tape exceeds
the scratch offset range`. A 32×32 contraction over 39 positions with
an active exponential weight, advancing pointers and three active
inputs reproduces this without Mamba or aliasing. A compile-time upper
bound of 64 with the same tail masks passes. This suggests an opportunity
to bound or rematerialize intermediates for dynamic dot loops.

```sh
python benchmarks/mamba/scaled_dot.py          # expected compilation error
python benchmarks/mamba/scaled_dot.py --fixed  # passes
```

**Saved output with loop-carried pointers, chunk scan.** Passing the
FP32 pre-gate buffer in `saved_output_args` fails with
`saved-output-args requires known pointer accesses`. A 32×32 scaled
product storing an accumulator and its square also fails with a fixed
loop bound. An explicit `vtc.saved_value` annotation for the same
accumulator passes. This appears to be a pointer analysis limitation.
Only the full-precision saved value is used in the integration.

```sh
python benchmarks/mamba/saved_dot.py              # expected compilation error
python benchmarks/mamba/saved_dot.py --annotated  # passes
```

## Upstream discrepancies

**BF16 packed chunk state.** The complete upstream SSD file passes
23/24 tests on both pins. `test_chunk_state_varlen[64-2-dtype2]`
fails in forward, before any autodiff. One of 39,321,600 coordinates
exceeded the original allclose bound. For sequence 70, head 46, feature 9,
state 22, the packed result was −0.012434319 and the single-sequence
result was −0.015921474. The direct FP64 reduction gives −0.014409185.
The paired and individual layouts use different chunk boundaries.
Rounding only scaled B to BF16 before each local dot and otherwise
computing in FP64 predicts both observations within 3e−8. This
explains the discrepancy on this machine. We kept the upstream check.

```sh
for arm in ref vtc; do
  (cd mamba-$arm && TRITON_F32_DEFAULT=ieee NVIDIA_TF32_OVERRIDE=0 python -m pytest -q \
    'tests/ops/triton/test_ssd.py::test_chunk_state_varlen[64-2-dtype2]')
done
python benchmarks/mamba/varlen_rounding.py
```

### BF16 cache update in decoding

We also ran the unmodified inference suite. The two trees passed 539
of 540 selective-update tests. In the remaining test three of 65,536
output coordinates failed the upstream tolerance. The updated cache
itself passed. For example, at [1, 3377] the Triton result is
0.044921875 and the PyTorch test expects −0.04736328125.

[The independent reconstruction](update_rounding.py) evaluates the
update and projection in FP64. Triton projects the accumulator before
converting it to BF16 for the cache. PyTorch projects the stored BF16
state and also rounds the SiLU gate. The FP64 calculation gives
0.04494129 before rounding. Rounding the cache changes this to
−0.04719697 and also rounding the gate gives −0.04725185. The two
models with a final output cast reproduce all three affected
coordinates exactly. The inference kernel is unchanged on the fork
and has no training backward.

```sh
export TRITON_F32_DEFAULT=ieee NVIDIA_TF32_OVERRIDE=0
for arm in ref vtc; do
  (cd "mamba-$arm" && python -m pytest -q --tb=short tests/ops/triton/test_selective_state_update.py)
  python benchmarks/mamba/update_rounding.py "$arm"
done
```

### Original decode and helper checks

The unchanged SISO inference test decodes all 2,345 steps of a batch
of 128. On a 32 GiB RTX 5090, indexing the 614,727,680-element
output in the upstream error metric exhausted GPU memory. The
[step harness](upstream.py) keeps both computations on CUDA and runs
the upstream statistic on the CPU with the original tensors, shapes,
thresholds and assertions. On both trees the output error was 0.0171
against 0.05 and all four terminal-state checks passed. Allow tens of
GiB of free host memory. The separate step-versus-forward reference
test ran on CUDA. It prints errors with its output assertion disabled.
The original rotary Q/K inference checks and both trapezoid backward
checks also passed. The latter two correspond to the non-Triton MIMO
primal and are unchanged.

```sh
export TRITON_F32_DEFAULT=ieee NVIDIA_TF32_OVERRIDE=0
for arm in ref vtc; do
  PYTORCH_NO_CUDA_MEMORY_CACHING=1 python benchmarks/mamba/upstream.py "$arm" step
  (cd "mamba-$arm" && PYTORCH_NO_CUDA_MEMORY_CACHING=1 python -m pytest -q -s \
    tests/ops/triton/test_mamba3_siso.py -k step_ref_vs_fwd_ref)
  (cd "mamba-$arm" && python - <<'PY'
from mamba_ssm.ops.triton.mamba3 import mamba3_mimo_rotary_step, mamba3_mimo_utils
mamba3_mimo_rotary_step.test_correctness_qk_inference()
assert mamba3_mimo_utils.test_dtrap_ddt_correctness()
assert mamba3_mimo_utils.test_dtrap_ddt_varlen_correctness()
PY
  )
done
```

### Long angle scan at the 2π boundary

[The angle stress test](angle_rounding.py) uses seed 42, 2,345 tokens,
eight heads and 32 angles. In **each** precision the same single
coordinate out of 600,320 on both trees was on the opposite side of
the 2π wrap from FP64. The raw primal fails the peak error limit.
The terminal state, all three input gradients, the zero cotangent,
a repeat and mutation checks passed. The circular errors also meet
the precision-specific limits. They do not override the raw failure.
The standalone command exits nonzero on both trees and keeps this
case separate from timing.

| Precision | Time, head, channel | FP64 | Triton | PTX tanh then FP64 | Worst input gradient L2, upstream / VTC |
| --- | --- | ---: | ---: | ---: | ---: |
| FP32 | 1292, 3, 3 | 0.000008483 | 6.283165 | 6.283166 | 6.14e−6 / 1.42e−7 |
| FP16 | 1765, 7, 15 | 0.00001882 | 6.28125 | 6.283182 | 2.07e−4 / 2.07e−4 |
| BF16 | 1610, 3, 12 | 0.00001838 | 6.28125 | 6.283183 | 1.65e−3 / 1.65e−3 |

The control samples just the upstream `tanh.approx.f32` helper,
then computes the multiplication, prefix scan and modulo in FP64.
This alone accounts for the turn choice at every discrepant
coordinate. The absolute circular error in FP32 is at most 5.78e−5
radians. The public forward retains the original PTX. This is a
forward numerical issue, separate from differentiating inline assembly.
A future change to the approximation should check both the raw angle
and its rotary consumer.

```sh
for arm in ref vtc; do
  python benchmarks/mamba/angle_rounding.py "$arm"
done
```

**Blackwell SISO regression.** With `return_final_states=False`,
`mamba3_siso_combined` returns a tensor. The upstream test unpacks
`out_kernel, *_`, losing the batch dimension. Its shape assertion fails
on both checkouts before computing the error. The diagnostic uses the
same 16×2048×32×64 batch, seed, step reference, error statistic and 0.05
limit. Retaining the tensor gives 0.037702 for both. The upstream batched
and variable-length training tests run to completion but several
numerical assertions are commented out upstream. We use independent
checks for the actual pass criteria.

```sh
for arm in ref vtc; do
  (cd mamba-$arm && python -m pytest -q tests/ops/triton/test_mamba3_siso.py -k blackwell)
  python benchmarks/mamba/blackwell.py "$arm"
done
```

**Mamba2 split convolution and SwiGLU.** In the frozen caller, an
additional 16-wide SwiGLU branch with no output projection references
`out0_recompute` before allocation, with and without RMSNorm. With
a projection and no RMSNorm, the weight gradient has shape 48×256
instead of 48×272. Only the RMSNorm plus projection case works. The
fork requests recomputation only for projection and preserves both
sets of columns. The independent check uses PyTorch FP64 depthwise
convolution, full causal attention and a linear projection. Run the
same four cases from the corresponding checkout with `causal-conv1d`
installed. Three upstream failures are expected.

```sh
for arm in ref vtc; do
  (cd mamba-$arm && MAMBA_DETERMINISTIC=1 TRITON_F32_DEFAULT=ieee NVIDIA_TF32_OVERRIDE=0 \
    python -m pytest -q --import-mode=importlib --tb=short ../mamba-vtc/tests/ops/triton/test_vtc_split.py)
done
```

### TileLang MIMO shared memory

Both packed and dense upstream smoke tests use 128-wide Q/K, 64-wide
V and rank 4. On the RTX 5090 the backward kernel requests 223,904
bytes of dynamic shared memory per block. The hardware limit is 101,376
bytes. Both pins fail with `tvm.error.InternalError: Failed to set the
allowed dynamic shared memory size to 223904`. The failing calls in
`mamba3_mimo_bwd.py:1513` and `mamba3_mimo_bwd_varlen.py:1586`
precede the Triton segment pullbacks at lines 1563 and 1611. This is a
hardware constraint on the TileLang schedule. The 64-wide rank-2
MIMO module tests pass. The smaller N16, P64, rank-4, eight-token
tests call both segment pullbacks. All 14 gradient comparisons with
the upstream FP32 reference passed in dense and packed mode on both
trees. We used TileLang 0.1.8 and apache-tvm-ffi 0.1.7.

The [test harness](upstream.py) also checks the four Boolean return
values from the original segment-sum tests. All four passed on both
trees without TileLang.

```sh
export TRITON_F32_DEFAULT=ieee NVIDIA_TF32_OVERRIDE=0
for arm in ref vtc; do
  python benchmarks/mamba/upstream.py "$arm" mimo
  (cd "mamba-$arm" && python -m pytest -q --tb=short tests/modules/test_mamba3_varlen.py \
    tests/ops/tilelang/test_mamba3_mimo.py -k 'True or smoke')
  (cd "mamba-$arm" && python -m pytest -q --tb=short tests/ops/tilelang/test_mamba3_mimo.py \
    -k 'N16_P64_R4_C8_BB128 and (test_mamba_mimo_bwd_combined_relative or test_bwd_varlen_relative)')
done
```
