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

All **12 eligible definitions** have VTC pullbacks. The paired suite
checks one generated reverse launch for each. The five other forward
definitions have no handwritten Triton derivative to replace. The
[validation results](VALIDATION.md) separate FP64 checks from upstream
tests, including the limitations of those tests.

**Long BF16 sequences need separate interpretation.** On the
[2,345-token SISO check](#long-sequence-siso-gradients), the individual
VJPs pass at the actual interface, while their composition exceeds
the angle-gradient error limit on both trees. The standalone
[angle wrap check](#long-angle-scan-at-the-2π-boundary) also reports one
raw forward mismatch per dtype. Both diagnostics retain the original
failure criteria.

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
| siso | mamba3/mamba3_siso_fwd.py | `mamba3_siso_fwd_kernel` | [FP64 checked](https://github.com/vimarsh6739/mamba/commit/69552f7d3) | Recurrent SISO with rotary PTX, state I/O, grouped Q/K and several specialized reverse passes |

## Handwritten reverse definitions

The ID links shared work and alternatives to the training primals.
The fork removes 11 manual definitions. It keeps 18 SSD and SISO
definitions for private helper APIs, upstream tests or unused variants.
No generated operator dispatches to them. The remaining four support
TileLang MIMO, whose main primal is outside Triton. They stay in the
MIMO path. The runner verifies the exact reverse launch names at
runtime in both arms.

| ID | Source | Triton definition | Fork status | Work |
| --- | --- | --- | --- | --- |
| swiglu | k_activations.py | `_swiglu_bwd_kernel` | Removed | XY, optionally also output |
| gated-norm | layernorm_gated.py | `_layer_norm_bwd_kernel` | Removed | Activation, affine partials, gate and optional output |
| layer-norm | layer_norm.py | `_layer_norm_bwd_kernel` | Removed | Activation, affine partials, residual and dropout |
| bmm | ssd_bmm.py | `_bmm_chunk_bwd_kernel` | Removed | One side of product |
| state-passing | ssd_state_passing.py | `_state_passing_bwd_kernel` | Removed | Reverse recurrence and decay partials |
| chunk-cumsum | ssd_chunk_state.py | `_chunk_cumsum_bwd_kernel` | Removed | Step, rate, bias after external prefix pullback |
| chunk-state | ssd_chunk_state.py | `_chunk_state_bwd_dx_kernel` | Retained, bypassed | x, dt and decay |
| chunk-state | ssd_chunk_state.py | `_chunk_state_bwd_db_kernel` | Retained, bypassed | B and optional decay |
| chunk-state | ssd_chunk_state.py | `_chunk_state_bwd_ddAcs_stable_kernel` | Retained, bypassed | Stable decay alternative |
| chunk-scan | ssd_chunk_scan.py | `_chunk_scan_bwd_dz_kernel` | Retained, bypassed | Gate, D, ungated seed, optional recomputation |
| chunk-scan | ssd_chunk_scan.py | `_chunk_scan_bwd_dstates_kernel` | Retained, bypassed | Previous states |
| chunk-scan | ssd_chunk_scan.py | `_chunk_scan_bwd_dc_kernel` | Retained, bypassed | C and optional decay |
| chunk-scan | ssd_chunk_scan.py | `_chunk_scan_bwd_dx_kernel` | Retained, bypassed | x and dt |
| chunk-scan | ssd_chunk_scan.py | `_chunk_scan_bwd_dcb_kernel` | Retained, bypassed | CB and optional decay |
| chunk-scan | ssd_chunk_scan.py | `_chunk_scan_bwd_ddAcs_unstable_kernel` | Retained, bypassed | Decay and skip via output identity |
| chunk-scan | ssd_chunk_scan.py | `_chunk_scan_bwd_ddAcs_stable_kernel_old` | Retained, bypassed | Earlier stable alternative |
| chunk-scan | ssd_chunk_scan.py | `_chunk_scan_bwd_ddAcs_stable_kernel` | Retained, bypassed | Stable within-chunk decay |
| chunk-scan | ssd_chunk_scan.py | `_chunk_scan_bwd_ddAcs_prev_kernel` | Retained, bypassed | Previous-state decay alternative |
| chunk-scan + chunk-state | ssd_combined.py | `_chunk_scan_chunk_state_bwd_dx_kernel` | Retained, bypassed | Shared x, dt and D for fused SSD |
| angle-dt | mamba3/angle_dt.py | `angle_dt_bwd_kernel` | Removed | Angle, time and initial state |
| segsum | mamba3/mamba3_mimo_utils.py | `bwd_dadt_cumsum_fused_kernel` | Removed | Prefix and suffix |
| segsum | mamba3/mamba3_mimo_utils.py | `bwd_segsum_dadt_kernel` | Removed | Segment matrix |
| segsum-varlen | mamba3/mamba3_mimo_utils.py | `bwd_dadt_cumsum_fused_kernel_varlen` | Removed | Packed prefix and suffix |
| segsum-varlen | mamba3/mamba3_mimo_utils.py | `bwd_segsum_dadt_kernel_varlen` | Removed | Packed segment matrix |
| MIMO | mamba3/mamba3_mimo_utils.py | `bwd_dtrap_ddt_kernel` | TileLang path | Trapezoid scheduling from non-Triton MIMO computation |
| MIMO | mamba3/mamba3_mimo_utils.py | `bwd_dtrap_ddt_kernel_varlen` | TileLang path | Packed equivalent, no matching Triton training primal |
| siso | mamba3/mamba3_siso_bwd.py | `mamba3_siso_bwd_kernel_dzdo` | Retained, bypassed | Gate and ungated output seed |
| siso | mamba3/mamba3_siso_bwd.py | `mamba3_siso_bwd_kernel_dqkv` | Retained, bypassed | Main reverse scan |
| siso | mamba3/mamba3_siso_bwd.py | `mamba3_siso_bwd_kernel_rotary_bias_angles` | Retained, bypassed | Rotary and angles |
| siso | mamba3/mamba3_siso_bwd.py | `mamba3_siso_bwd_kernel_dk_state_post` | Retained, bypassed | Key state |
| siso | mamba3/mamba3_siso_bwd.py | `mamba3_siso_bwd_kernel_ddt_dtrap_dinput_states` | Retained, bypassed | Time, trapezoid and initial states |
| MIMO | mamba3/grouped_head_reduction.py | `_reduce_grouped_qk_grads_and_bias_partial_kernel` | TileLang path | Grouped Q/K and bias partials |
| MIMO | mamba3/grouped_head_reduction.py | `_finalize_qk_bias_kernel` | TileLang path | Final bias reduction |

## Other launchable definitions

These are coverage gaps for a *paired* comparison. A cache update
would need a differentiable state contract and a way to reconstruct
overwritten inputs. The experimental and final-state helpers would
need new backward APIs and independent baselines. We have no
evidence of an intrinsic VTC failure on these five kernels.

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

These notes describe the initial integration. The
[performance study](performance.md) records subsequent changes to the
primals, schedules and saved values. The [runner guide](README.md#saved-tensors-and-work-outside-the-measured-kernels)
summarizes the current storage costs.

Seven representative cases use one upstream reverse Triton launch.
These are SwiGLU, both norms, one-sided BMM, state passing, chunk
cumsum and angle-dt. Some include PyTorch reductions. The other five
use two launches for chunk state and each segment-sum kernel, and
five for the gated scan and gated SISO. Ungated SISO uses three. The
two-sided BMM configuration uses two upstream launches. See
[measurement scopes](README.md#timing) for details.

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
  saved outputs. Shared affine gradients use at least FP32. The upstream
  suite passed 40 cases with 24 upstream skips. Four configurations per storage dtype
  and reduction mode cover padded recomputation, both gate orders,
  saved-statistic integrity and pre-gate LayerNorm without bias.
- **LayerNorm** passes the three pointer heuristics directly at both
  launch sites to put the existing autotuner directly over the JIT
  function. Its normal forward uses zero affine row stride. Autograd retains the input, optional
  residual and second input by reference in place of the accumulated
  residual. This can keep more input storage alive. It reuses forward
  RNG seeds, mean and reciprocal standard deviation. Tests cover parallel
  outputs, prenorm residual seeds, mixed precision, row scaling, masks
  and the linear wrapper's recomputation. Single-output losses seed each
  parallel output and the residual independently. Row scale stays passive.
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
  initial state, nonzero initial state, packed resets, and losses on
  the history or terminal state alone.
- **Chunk cumsum** returns both FP32 outputs. The benchmark supplies
  nonuniform cotangents to both. Only the handwritten worker runs a
  separate reverse prefix sum, included in full GPU time. Compare
  `gpu_step` here. The SSD helper also accepts pre-scanned seeds. For
  that entry a constexpr switch stops the same primal just before
  `tl.cumsum`. Deterministic mode expands the small per-head parameters
  across chunks and reduces their independent gradients in fixed order.
  `strong_zero=True` prevents a masked `0 * exp(100)` from producing
  NaN in softplus reverse. Tests cover exact clamp endpoints, the linear
  branch, both seed conventions and destination padding. The decay rate
  gradient is exactly zero for a loss on the processed steps alone.
- **Chunk state** differentiates the original forward together for B, x,
  time steps and prefix decay. The same grid and autotune candidates
  are used. The chunk size is now constexpr and the K loop goes to that
  bound. Existing masks zero all padding, including extra iterations
  in the tail. The public wrapper has no sequence IDs. A separate raw
  VJP test covers packed resets. Full and short final chunks passed
  against the FP64 contraction with nonuniform cotangents. Flat log
  decays test the derivative at the exponential clamp boundary.
- **Chunk scan** measures CB as its own input. Both workers return
  gradients for CB, x, step, log prefix, C and previous states, plus
  skip and gate when present. The reference follows `ChunkScanFn`
  through five reverse launches, stopping before BMM. The public
  wrapper on the fork composes the generated scan and BMM. Only
  reverse uses full static chunk/state bounds, with original causal
  and tail masks. For an FP32 gate it consumes the existing pre-gate
  output. Narrower saved values cannot replace the FP32 accumulator
  and use recomputation. Tests cover both wrapper paths and a packed
  partial chunk with a per-head skip. An all-zero decay case checks
  gradients on tied log prefixes. Most of the 32 upstream kernel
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
- **Dense segment sums** have two contracts. The raw VJP seeds the three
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
  passive. Raw and consumer tests cover inactive slots, partial chunks,
  consecutive single-token sequences and exact tiles. The paired cases check both
  unaligned and aligned boundaries. Both embedded upstream validation
  functions returned true. This path uses eager replay because both
  original mapping functions read device offsets on the host.
- **SISO** keeps the original two-phase primal, Blackwell stage
  pruning and TMA descriptors. Forward preprocessing and the generated
  replay share a Q/K preparation helper. Replay performs the same bias,
  rotation, trapezoid scaling and casts inside the recurrent loop,
  avoiding differentiation through a write and reload of the Q/K
  intermediates. Only replay replaces active sin/cos PTX with math
  builtins. It selects the last key and value in the primal, so VTC
  also differentiates the terminal-state gathers. The shared helper
  explicitly zeros masked bias lanes before the unmasked QK dot
  product. The wrapper saves input references and the angle
  scan's output. Backward no longer needs the per-chunk state, decay
  history or ungated output.
  The runner stops at the angle scan boundary. The public wrapper
  additionally calls the generated angle VJP and adds both DT
  contributions. The FP64 runner uses a step recurrence. Fork tests
  use a separate quadratic attention expression. The frozen backward
  combines BF16 saved states with the activation dtype, which fails
  for raw FP32 at its dot product. The paired comparison uses BF16
  as in the public API. A raw FP32 fork test remains independently
  checked. Additional cases cover initial-only and terminal-only
  state handling with BF16 biases, both gate and skip, and partial
  heads. All nine fork tests compare against FP64. Individual losses
  also exercise every returned terminal state in isolation. The long
  single-kernel comparison uses one Q/K group with eight value
  heads over 2,345 tokens, 64-token chunks and 128×64 head
  dimensions. It starts with already accumulated BF16 angles,
  so the primary output, terminal states and all 14 input gradients
  test the recurrent kernel independently of the angle scan.
- **State-passing determinism** now has a [separate regression](https://github.com/vimarsh6739/mamba/commit/da25adac0).
  Repeated VJPs at width 1024 showed a 5.96e−8 change in the log
  decay gradient. Deterministic mode gives feature blocks independent
  copies of the decay and sums their gradients in order. The width-4099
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
  give exact repeats. The two modes pass 14 fork cases covering
  plain, parallel, dropout, row scaling, linear recomputation, FP16
  input with FP32 residual and double parallel branches.
- **Composed SSD** uses [five generated VJPs](https://github.com/vimarsh6739/mamba/commit/9a268ca62)
  in Mamba2, recomputing the four inputs to the final scan as in
  upstream. It adds contributions from the scan, state, product
  and step kernels in FP32 and fills the caller's possibly padded
  buffers. The combined launch is outside the single-kernel timings.
  Six tests passed against the FP64 token recurrence with the normal autotuner and with deterministic
  configuration selection. The three upstream Mamba2 model tests
  passed with the normal autotuner.
- **Mamba2 split convolution** now [routes the two generated results](https://github.com/vimarsh6739/mamba/commit/59ac8f308)
  to the projection input. This matters when the Mamba block has a
  separate SwiGLU branch. Four FP64 tests cover the presence and
  absence of both RMSNorm and the projection, including nonuniform
  output and terminal-state seeds. They use the optional convolution
  extension and stay outside the single-kernel comparisons.

### Double input storage

The extra [storage checks](storage.py) use the existing FP64
oracles, launch counts, mutation and zero-seed checks. The normal
runner still uses FP32, FP16 and BF16. A double input tensor does
not change a primal's explicit casts to FP32 or BF16. These tests
use the thresholds for that arithmetic. They are separate from the
paired counts and timings.

Early bindings unconditionally allocated shared or widened input
gradients in FP32. This gave VTC a double primal and a narrower
shadow, which raised `Unsupported derivative dtype`. This was a
**caller error**. The fork now allocates a compatible type for
each active input. It keeps FP32 accumulation for half and single
precision and still returns FP32 where the original Python helpers
require it, including the cumsum parameter gradients and MIMO's
log-input gradient. The individual changes cover
[gated norm](https://github.com/vimarsh6739/mamba/commit/e128e09),
[parallel LayerNorm](https://github.com/vimarsh6739/mamba/commit/3396ad3),
[state passing](https://github.com/vimarsh6739/mamba/commit/60e2621),
[chunk cumsum](https://github.com/vimarsh6739/mamba/commit/b4a40af),
[chunk state](https://github.com/vimarsh6739/mamba/commit/bc9f432),
[chunk scan](https://github.com/vimarsh6739/mamba/commit/af1d0ce),
[BMM](https://github.com/vimarsh6739/mamba/commit/81dc0f9),
[both segment kernels](https://github.com/vimarsh6739/mamba/commit/db3d9d9)
and [SISO](https://github.com/vimarsh6739/mamba/commit/38f5901).

The generated BMM passed FP64 with a double first factor and FP32
second factor, including both input gradients. The largest relative
L2 error was 1.35e−7. The frozen forward ran on these inputs, but
the handwritten backward reported a 491,520-byte shared-memory
request on a device limited to 101,376 bytes. No paired double BMM
timing is reported.

The gated norm computes in FP32 even for double destinations. In
a separate check requiring the default FP64 `assert_close` tolerance
of 1e−7 between original and recomputed values, six configurations
failed on each tree. The maximum absolute differences were 1.43e−6
upstream and 9.54e−7 on the fork. The generated reverse with and
without output recomputation also differed in low bits for one
double case. Each specialization repeated bitwise in deterministic
mode. The tests compare each to the same independent FP64 equations
with the FP32 error bounds.

The `--wide` controls widen **all** FP32 inputs. Four configurations
failed in the original forward and the fork's forward, before AD.
The BMM and scan reported shared-memory requests of 491,520 and
460,800 bytes respectively. For chunk state and SISO, Triton
rejected a loop-carried accumulator changing from FP32 to FP64.
These are upstream type or resource constraints on this device.
See [the separate commands](README.md#double-input-storage).

## Compiler observations

**Forward schedule selection.** Each worker runs the upstream
autotuners independently. The selected forward grid, warps, stages
and tile sizes can differ even when the same algorithm is used.
Both workers record the selected configuration and the native
kernel hash. Before attributing a training-time difference to the
pullback, check the forward launches as well as any change to what
is saved. Use the backward phase for the isolated reverse comparison.
The [validation record](VALIDATION.md) includes measurements of
agreement between the two arms.

**SISO memory and scheduling.** The generated scan should fit the
upstream 64-token chunks and 128×64 head dimensions. In a two-warp
candidate on sm_120, ptxas reported a 54,424-byte per-thread stack
even for one 67-token sequence with two heads. The corresponding
compiled scratch allocation was just 232,192 bytes per program.
The launch failed with `Triton Error [CUDA]: out of memory` under
contention. The same binary succeeded with 23.9 GB free before launch
and 11.8 GB free after launch. These are driver-level observations on
a shared card. A 19-chunk upstream batch had 1,572,352 bytes of global
scratch per program and a 48,176-byte per-thread stack for the
two-warp candidate. The cached allocator's peak alone does not
explain this pressure. Investigate spill and live-range reduction
across the fused preprocessing, recurrent dots, descriptor accesses
and their adjoints. Packed replay also bounds every program by the
whole packed length. A tighter compiler bound or cheaper
rematerialization could avoid substantial work and storage on short
sequences. No tuning candidates were removed from the integration.

```sh
export TRITON_CACHE_DIR=$(mktemp -d)
python run-benchmark.py mamba --op siso --config wide --check-only --report results/siso-wide.json
find "$TRITON_CACHE_DIR" -name mamba3_siso_fwd_kernel.cubin -exec cuobjdump -res-usage {} \;
```

In the upstream packed case the offsets describe eight sequences of
length 2,345 through 2,352. Each needs 37 iterations. The conservative
bound for all 18,788 tokens is 294 iterations. The first two-warp
candidate used **24,312,704 bytes per program**. Across eight sequences
and 32 heads this is 5.80 GiB in compiler scratch alone. `cuobjdump`
reported a 47,912-byte per-thread stack. A process using about 4 GiB
before the first launch reached 20.7 GiB in `nvidia-smi`. It retained
about 14.5 GiB between launches. These numbers include the upstream
test harness. The sum of per-program scratch and driver allocations can
exhaust a 32 GiB device under contention.

```sh
export TRITON_F32_DEFAULT=ieee NVIDIA_TF32_OVERRIDE=0
PYTORCH_NO_CUDA_MEMORY_CACHING=1 python benchmarks/mamba/upstream.py vtc siso \
  --memory-fraction 0.42 -k combined_varlen
```

**Shared inputs and deterministic reduction.** Under Mamba's deterministic
mode we expect bitwise repeated parameter and state gradients. The
unpartitioned generated adjoints used concurrent additions across
programs. A model input gradient varied by 1.49e−8, which correctly
failed the upstream equality assertion. The integrations described
above use independent input replicas and reduce their FP32 gradients
in fixed order only when requested. Compiler support for deterministic
partial reductions would avoid copying inputs to obtain separate
accumulator addresses. The default uses the original grid and shared
parameters. Reproduce the model test with the optional convolution
dependency in [the test instructions](README.md#additional-tests).

```sh
(cd mamba-vtc && python -m pytest -q tests/test_determinism.py -k test_mamba2)
```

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

### Dense segment sums at a partial chunk

The frozen forward accepts lengths that are not multiples of the
chunk size. Its vector load masks time steps beyond the last token,
but a [second load of the same vector](https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/mamba_ssm/ops/triton/mamba3/mamba3_mimo_utils.py#L503)
uses no mask when constructing the lower triangle. This can read
outside the input view. The [fork](https://github.com/vimarsh6739/mamba/commit/c921fd473)
broadcasts the first load, which already uses zero padding.

[The diagnostic](segment_tail.py) keeps a 64-element allocation
and passes only its first 59 elements to the kernel with 32-token
chunks. Changing the last five values from zero to −0.25 changed
**145 entries** of the frozen segment matrix by up to 1.25. All
were in the five padded rows. The same change affected zero entries
on the fork. All valid rows and both vector outputs matched exact
FP64 sums in both runs on each side. The test never accesses
unallocated storage. The first command exits nonzero to report the
discrepancy. The paired dense consumer requires aligned lengths.

```sh
python benchmarks/mamba/segment_tail.py ref
python benchmarks/mamba/segment_tail.py vtc
```

### Causal chunk BMM

The private `_bmm_chunk_fwd` docstring promises the upper triangle
when `causal=True`. The kernel skips tiles whose first column is
past their last row. It guarantees the **lower** triangle instead.
This is a documentation mismatch in the original checkout. Standard
SSD uses the full product.

[The diagnostic](bmm_causal.py) fills a warmed output allocation with
NaNs before the original kernel writes it. The top-right element
`(0, 255)` in a 256×256 chunk remains unwritten on both checkouts.
Every lower-triangle element is written and agrees with the FP64
matrix product. The number of additional entries written above
the diagonal depends on the selected tile.

With a nonuniform lower-triangle cotangent, both factor gradients
agree with FP64 autograd. The test repeats the VJP after an exact
zero seed, checks the original tensors and verifies the two upstream
launches or one generated launch. It is separate from the two dense
BMM comparisons because the remaining outputs are unspecified.

```sh
for arm in ref vtc; do
  python benchmarks/mamba/bmm_causal.py "$arm"
done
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

### Long-sequence SISO gradients

The upstream training tests print a 95th percentile of coordinate
errors for coordinates with reference magnitude at least 0.01. They do not
assert the displayed tolerances. For the angle gradient in the
2,345-token split batch and the packed case, respectively, this
metric is 22.2% and 24.4% on the frozen tree and 22.1% and 23.9%
on the fork. The upper tail warrants a check beyond pytest's exit code.

[The diagnostic](siso_rounding.py) uses the first head of sequence zero
from the upstream batched test. Its angle and time gradients do not
depend on other heads. It uses the same two calls, input generation and
terminal cotangents. It records the angular inputs and their cotangents
at the boundary between the kernels. Each half is checked against
independent FP64 causal attention and an FP64 prefix scan, using the
actual initial states, output seeds and boundary data. A separate
[CPU test](test_siso_oracle.py) cross-checks the quadratic oracle with
the step recurrence.

| Tensor | Upstream relative L2 | VTC relative L2 |
| --- | ---: | ---: |
| Half 1, SISO angle cotangent | 0.004235 | 0.004476 |
| Half 1, angle-dt input gradient | 0.001642 | 0.001695 |
| Half 1, angle-dt step gradient | 4.241e-06 | 8.554e-08 |
| Half 1, angle-dt initial angle gradient | 1.672e-08 | 1.917e-08 |
| Half 2, SISO angle cotangent | 0.004337 | 0.004762 |
| Half 2, angle-dt input gradient | 0.001622 | 0.001688 |
| Half 2, angle-dt step gradient | 4.66e-06 | 8.466e-08 |
| Half 2, angle-dt initial angle gradient | 1.505e-08 | 1.016e-08 |
| Composed angle gradient | 0.0385 | 0.03866 |
| Composed step gradient | 0.007971 | 0.008128 |
| Composed initial angle gradient | 0.01498 | 0.01625 |

Both isolated pullbacks satisfy the BF16 limits in each half.
For the initial angle, the isolated VTC scan's relative error is
below 2e−8 given the actual incoming cotangent. After composition
the VTC initial-angle gradient reaches 1.625% relative L2, just over
the limit. The original is close at 1.498%. Both implementations
**exceed the 1.5% relative L2 limit for the angle gradient**.
The additional error appears when propagating the rotary
cotangent across the two kernels.

An FP64 computation that applies only the public BF16 casts on the
angle inputs, scan outputs and intermediate angle state differs from unrounded FP64 by 2.56%. This establishes a
precision contribution. It does not account for all the error.
The cumulative angle VJP adds many signed rotary contributions, so
local errors can grow relative to their sum. Investigate the precision
of the inter-kernel angle values and cotangents before using this
composite for performance work. The benchmark thresholds and original
public dtypes are unchanged. The diagnostic exits nonzero if
any of the three composed gradients exceeds either error limit.

```sh
export TRITON_F32_DEFAULT=ieee NVIDIA_TF32_OVERRIDE=0
for arm in ref vtc; do
  PYTORCH_NO_CUDA_MEMORY_CACHING=1 python benchmarks/mamba/siso_rounding.py "$arm"
done
```

For the original packed test we also observed the first 2,345-token
sequence and head zero, this time with one angular scan. The script
uses the upstream inputs, outputs and seeds with CPU offload.

| Packed sequence zero | Upstream relative L2 | VTC relative L2 |
| --- | ---: | ---: |
| SISO angle cotangent | 0.004097 | 0.004633 |
| Angle-dt input gradient | 0.001693 | 0.001636 |
| Angle-dt step gradient | 2.567e-06 | 9.87e-08 |
| Angle-dt initial angle gradient | 2.054e-08 | 2.812e-08 |
| Composed angle gradient | 0.04526 | 0.03007 |
| Composed step gradient | 0.0063 | 0.006719 |
| Composed initial angle gradient | 0.01293 | 0.01034 |
| BF16 angle casts only, angle gradient | 0.02005 | 0.02005 |

All the isolated checks use the same limits as the split batch.
The composed angle gradient again exceeds the BF16 criterion in
both implementations. The composed step and initial-angle gradients
pass these limits on the packed sequence.

```sh
for arm in ref vtc; do
  PYTORCH_NO_CUDA_MEMORY_CACHING=1 python benchmarks/mamba/siso_rounding.py "$arm" --packed
done
```

### Blackwell SISO regression

With `return_final_states=False`,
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

### Mamba2 split convolution and SwiGLU

In the frozen caller, an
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
trees. The two versions returning output before the reduction over
MIMO ranks also passed, with 11 input gradients checked in each. See
[optional MIMO tests](README.md#optional-mimo-caller-checks).

The [test harness](upstream.py) also checks the four Boolean return
values from the original segment-sum tests. All four passed on both
trees without TileLang.

### FP64 check of the public MIMO caller

The [caller diagnostic](mimo_composed.py) uses the same dimensions
as the Mamba-3 module tests for the projection widths, rank and
chunk size. Both projections have width 64. The MIMO rank is 2 and
the chunk size is 16. The same 48 tokens are tested as one sequence
and as three packed sequences of lengths 13, 18 and 17. Both
checkouts passed for the output and **all 14 input gradients** at
the paired suite's BF16 thresholds. The test also checks a zero
cotangent and a repeated pullback and fingerprints the original
inputs, cotangents, outputs and saved tensors.

The two CPU references in the frozen TileLang tests use different
rotary conventions. The token recurrence rotates adjacent channels.
The chunk formula and MIMO kernel pair the first quarter of Q/K
with the third quarter. For the token recurrence we interleave the
halves of Q, K and their two biases. This permutation keeps each dot
product unchanged and puts the matching channels next to each other.
[A CPU test](test_mimo_oracle.py) compares the resulting FP64 outputs
and all input gradients with the original chunk reference in its
native layout. Both dense and packed checks pass at `atol=rtol=1e-10`.

| MIMO layout | Worst upstream L2 | Worst VTC L2 | Tensor |
| --- | ---: | ---: | --- |
| Dense | 0.01164 | 0.01164 | Angle input gradient |
| Packed | 0.009943 | 0.009943 | Angle input gradient |

We also checked the entire Triton launch sequence in the warmed
backward. Both implementations recompute the segment sums and run
the two grouped reductions and the trapezoid pullback. The fork then
runs the generated dense or packed segment VJP followed by the
generated angle VJP. The main forward and backward remain TileLang.
These two additional checks are outside the single-kernel counts
and timings.

There is a second TileLang scheduling constraint. The upstream
N16, P64, rank-4, eight-token backward tests explicitly pass
`bb_threads=128`. The public caller defaults to 256 threads. At
that width and rank, the default fails in the TileLang backward
compiler on both trees with `m_warp * n_warp must equal num_warps,
m_warp: 1, n_warp: 1, num_warps: 8`. It occurs before either
generated pullback. We left the schedule unchanged.

Use the [optional TileLang environment](README.md#optional-mimo-caller-checks).
The second command reproduces the default N16 failure.

```sh
for arm in ref vtc; do
  python benchmarks/mamba/mimo_composed.py "$arm"
  python benchmarks/mamba/mimo_composed.py "$arm" --n16
done
```
