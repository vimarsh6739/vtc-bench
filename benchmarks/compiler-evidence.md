# Why the generated kernels changed

[Mamba](mamba/performance.md) · [EquiTriton](equitriton/performance.md) · [Measurement protocol](kernel-protocol.md)

The operator changes establish a new baseline for compiler work. For
example, batching more normalization rows per program makes the backward
faster but creates several writes to one statistics buffer. The compiler
needs to distinguish those writes before it can reload the saved values.
The [74 fixed-launch comparisons](kernel-results/compiler.csv) use the same
operator and launch across each pair of compiler revisions. They give
three-run medians, ranges, launch settings, gradient error and selected
IR counts. Each compiler revision uses a separate Triton cache. A blank
time denotes a failed numerical check. Some later changes have only
targeted tests or pilot timings. The [handwritten comparison](kernel-results/backward.csv)
covers stock through dev41. The notes below also cover the dev42 changes.

## When can a gradient update become a store?

An address has to be unique across **all** active lanes, iterations,
store sites and programs. To replace an addition by a store we also need
to know that the destination starts at zero. A contiguous input alone
establishes neither fact. VTC now [passes known outer strides](https://github.com/EnzymeAD/vtc/commit/19286f93a494141c187a3fd5af3f5fa818881733)
to the existing address analysis. These are facts about the actual
tensor and launch. The proof still has to succeed.

* [Clipped chunks][bounds] matter for a sequence of 103 tokens with
  64-token tiles. Without the mask, lanes 39 through 63 in the second
  tile appear to write into the next batch. A bound
  `lane < min(64, length - start)` implies both inequalities. The
  compiler checks for signed overflow across the unmasked grid before
  using them. It preserves the predicate on the memory operation.
  This eliminates the atomic update for the time-step gradient. The
  per-head parameter still receives contributions from several chunks.
* [FP64 stores][fp64] use the same ownership proof for interleaved
  Cartesian coordinates. The byte scaling changes with the element
  width. The generated store preserves double subnormals and converts
  either sign of zero to positive zero, as adding to positive zero would.
  Prefilled buffers and possibly overlapping updates keep their atomics.
  On 131,072 FP64 rows this removed three atomics in each test. Direct
  order 1 fell from 4.064 to 3.360 µs. Direct and fused order 2 changed
  by less than 0.002 µs each.

## When can a reverse pass leave the seed untouched?

An overwritten primal output normally consumes its incoming cotangent.
If the caller discards the final shadow, a clear still matters when a
later read could observe it. EquiTriton's fused orders 0–2 write nine
columns. The constant first column has a zero derivative. Its seed load
disappears, which used to prevent the proof for the other eight columns.

1. [Compare unpaired clears with every live seed load][seeds]. This
   removes the nine clears only if the full sets of addresses are
   disjoint from the relevant remaining reads. A fixed FP32 launch with
   131,072 rows fell from 13.408 to 2.336 µs. It went from twelve stores
   to the three coordinate gradients.
2. [Remove the now redundant synchronization][sync] separately. The
   first change still left eight barriers. Only a barrier introduced by
   AD for a replicated seed read qualifies. The proof requires an
   isolated block and rules out unsafe dependencies, unknown effects,
   volatile loads and ordered atomics.
3. [Allow a saved output to use the same proof][saved]. A saved primal
   must remain valid. The reverse pass may still discard its final
   shadow. This case matters for callers using `saved_output_args`.
   The default projections only provide cotangents, so this change is
   measured as an API control.

### State passing

The loop reads a different state seed on every iteration. The last
iteration reads the final-state seed instead. With eight chunks, let
`j = 7 - i` denote the original iteration. The reverse reads row
`j + 1` only when `j < 7`. Otherwise it reads the separate final
state. Row zero is read after the loop. Ignoring the branch would
suggest that row eight could alias the next sequence, and that the
final state could be read eight times.

The [guard analysis][guards] includes the constraints on both branch
arms when checking seed addresses. The proof covers the whole grid,
including the iteration dimension. It leaves the clears in place when
the predicate is unknown or the clear and corresponding seed load are
in different arms. In [19,584 generated cases](kernel-results/guarded.csv)
this proved 2,226 safe removals, up from 816. The compiler retained all
12,885 clears needed for correctness.

[Removing the barrier][barriers] needs an additional proof. A block
barrier can also order unrelated updates. In particular, a relaxed
floating-point atomic add with an unused result is safe here only
when the destination is never read and no two updates **within the
same program** can collide, even across iterations. Distinct programs
can still contribute to that value. Of [7,200 loop
cases](kernel-results/barriers.csv), 762 allowed removal and 6,438
needed the barrier.

### A sum with no observable primal result

For `y += x_i`, every contributing program receives the same incoming
`dy`. The update preserves the seed of the old value of `y`. If the
caller discards the primal result and all accesses through every view
of the pointer are relaxed floating-point atomic adds with unused old
values, [discard the updates][discard] and retain the seed reads.
An ordered update could synchronize other accesses. A readback or use
of the old value could observe the running sum. All three prevent the
rewrite. The compiler dropped 96 of [480 test
reductions](kernel-results/discard.csv) and preserved all 384 controls.
The previous compiler could require a primal buffer for the same
operation, so this interface change has no direct two-version timing
with `DuplicatedNoNeed.from_seed`.

This matters for Mamba's block product. Splitting the contraction
dimension among programs gives each program its own input slice
and one partial product. A forward implementation of that partition
would have to combine the partials. For reverse mode the program only
needs to read the output cotangent for its tile. VTC differentiates
the partitioned Triton primal and can omit its terminal sum, leaving
the ordinary forward launch unchanged. A gradient that still receives
updates from multiple programs retains its own accumulation.

## When is recomputation cheaper?

* **Chunk state** uses a final log decay minus each lane's log decay.
  [Replay the subtraction][tape] if the tape indices match and both
  operands can be recovered from immutable inputs. Keep operand order
  and the original arithmetic. This removed 512 bytes of scratch per
  program and one barrier at a chunk size of 128. The full and partial
  chunk timings fell from 12.416 to 12.096 µs and 13.408 to 12.961 µs.
* **Normalization** already writes the FP32 reciprocal standard
  deviation. [Recognize the guarded derivative of `1 / sqrt(v)`][reciprocal]
  and use the saved reciprocal in fast math. The zero-variance guard
  can use the magnitude of the saved inverse. This saves the variance
  reduction and square roots. A second [proof for unrolled stores][unroll]
  allows separate rows of the same statistics buffer. A masked store
  can invalidate the proof even though it cannot supply a reload.
  In FP32, the first change cut the normal LayerNorm case from 1.344 to
  1.152 µs. The second cut the large parallel LayerNorm case from
  13.376 to 10.272 µs and large gated normalization from 5.600 to
  5.024 µs.

## How many rows need to stay live?

Unrolling four rows of LayerNorm allows one program to combine four
contributions to the affine parameter gradients. Ordinary reverse AD
can first load and normalize all four rows, then consume their output
seeds in reverse order. While the program reduces the last row it still
holds three rows of values. That can limit how many programs fit on an
SM or force spills.

[Schedule the immutable loads by row][schedule] after recovering the
saved statistics. Starting with the first reverse row, move each
input and its arithmetic to the first operation that needs it. A
weight used across rows is still loaded just once. The compiler
preserves reduction order, seed loads and gradient stores. This
requires a known read-only input or a disjoint argument with no
conflicting accesses through any view. A volatile load, barrier or
ordered atomic blocks the move.

[The scheduling checks](kernel-results/schedule.csv) cover 1,920
programs compiled before and after the change. The pass moved loads
in all 480 eligible programs and none of the 1,440 controls. The
tests vary row width, data type, masking, operand order and expression
depth. The tuning search still chooses how many rows and warps to use.

## When should a reverse loop load its inputs?

The scan first multiplies a query tile by the previous state, then
accumulates a causal product. Its reverse processes the causal loop
before taking the two derivatives of the query-state product. Loading
both operands before that loop ties up registers throughout the sweep.
[Moving the loads][delay] just past the loop shortens the live ranges.
For a large FP32 launch the register count fell from 255 to 168 per
thread. The gated and plain kernels went from 44 and 46 reported spills
to zero at the same launch geometry.

The transformation requires an immutable two-dimensional input, a
single post-loop use, and a loop and downstream code containing dots.
It also handles one intervening widening cast. It skips volatile reads,
explicit cache policies, barriers and ordered atomics. The load stays in
the same basic block. The loop body and the order of accumulation stay
unchanged.

### Long state vectors

When the state product also needs a loop, holding the entire FP32
seed and history until the second loop creates a different problem.
The gradient of the scale uses a row sum of their product. The two
input gradients use a scaled, rounded seed. [Schedule those two
calculations][sweep] before the first loop. The values that stay live
across that loop are now a row vector and a low-precision tile.
All operands must already be available. Only pure arithmetic moves.
The reduction tree and the order of memory operations stay unchanged.
The matcher moved 72 of [648 test cases](kernel-results/sweeps.csv).
The controls include computations dependent on the first loop and
products with other users.

There is also a large loop-carried tile used only in a row sum.
If the initial tile is zero and the additions can be reassociated,
[reduce each contribution inside the loop][rows]. For a 64 by 32
tile this keeps 64 FP32 values live instead of 2,048. A signed upper
bound on the number of iterations is sufficient for the cost test.
The loop still stops at the original causal bound. The [row-sum
controls](kernel-results/row_sums.csv) include strict additions,
nonzero initial values, unknown bounds and unsigned comparisons.

## How much precision do the dots need?

A zero mask in a causal scan can hide a product whose inputs were
extended from FP16 or BF16. [Recover both inputs][mask] only when the
masked product already rounds to their original type. The accumulator
stays FP32. A genuinely FP32 gate seed does not qualify.

The chunk-state product rule for `A @ (B * scale)` can produce two
dots from the same FP32 cotangent. If the first already has a rounded
copy, [share that copy][partner] when the other dot has the corresponding
operands and its two product-rule users are fast FP32 multiplications
that reach gradients. Apply their scales to the FP32 accumulator.
This is a **fast-math precision tradeoff**. In particular, converting
the seed to FP16 can underflow or overflow. The measured error limits
apply to the tested inputs.

The [explicit opt-in][precision] matters because Enzyme can generate
fast operations even when the user requested strict math. The original
unmasked rule could still round the second seed in that case. With
`fast_math=False` it now leaves the second dot at its original
precision. With fast math, [follow a zero-padded select and a second
scale][causal] to the same pair of gradient products. The mask stays
in place. This enables low-precision dot inputs in the causal loop
while keeping the accumulation and scale gradients in FP32.
The [paired-dot controls](kernel-results/paired.csv) cover 84
unmasked and 204 masked cases. With the option on, 12 and 24 cases
respectively qualify. With the option off, none qualify.

## Why does a polynomial derivative have excess multiplications?

Reverse mode visits each product separately. Even for `(c*x)*x` the
two contributions can arrive as `(s*x)*c` and `s*(c*x)`, where `s`
is the incoming cotangent. An ordinary common-subexpression pass sees
different expressions. The following steps operate on FP32 or FP64
gradient arithmetic.

| Opportunity | Transformation and limits |
| --- | --- |
| [Existing product][reuse] | Reuse the earlier expression when the affected derivative multiplications allow regrouping. Preserve the rounded primal product. |
| [Scaled square][square] | When the two terms feed one sum, form the scaled seed once with an exactly doubled finite coefficient. Reject an overflowing coefficient. |
| [Repeated scale][coefficients] | Expose `s*c` in `(s*x)*c` and `(s*y)*c` for a common normal splat. Leave observable intermediates in place. |
| [Repeated terms][repeat] | Look for two equal or commuted products in one accumulation chain before they have been merged. Fold the factor of two into an available coefficient. |
| [Successive powers][powers] | Follow the seeds of the power chain. For instance, `a + s*x² + 2*(b+s*x)*x` becomes `a + 2*b*x + 3*s*x²`. Use the existing rounded powers. |
| [Common factors][factor] | Combine `a*x` and `b*x` as `(a+b)*x`. Search the last eight summands through at most two levels of single-use products. Run this after the more specific square and power patterns. |

These identities change floating-point rounding. Intermediate sums and
products have to stay in range. Enzyme can mark derivative arithmetic
fast independently of the caller's VTC math policy. The compiler
[requires a separate opt-in][policy] as well as the local fast-math
flags. [VTC requests it](https://github.com/EnzymeAD/vtc/commit/c9cf911acf0101965a3344c3fbfc51c65f1230f6)
only for `fast_math=True`.

Fewer arithmetic operations do not guarantee lower latency. At 131,072
FP64 rows, factoring reduced the direct order 9 multiply count from 791
to 747 and took 222.691 µs instead of 237.827 µs. Direct order 7 went
from 406 to 393 multiplies but slowed from 118.657 to 121.825 µs.
Folding successive powers separately helped order 9 and hurt order 10.
Each comparison has its own baseline runs. The individual speedups
do not multiply to give the effect of the entire pipeline.

For half precision the pressing problem was early rounding. The
[widening change][widen] keeps an isolated fast product and sum in FP32
until the gradient update. It leaves the forward powers, shared partials
and ordinary casts alone. This recovers two previously failing derivative
cases. Their speedups against a failing baseline are undefined.

## Can we share products before taking derivatives?

Suppose two output columns contain `((a*x)*y)*x*y` and
`((b*y)*x)*y*x` for constants `a` and `b`. Each uses the monomial
`m = (x*y)*(x*y)`. When AD sees that shared expression it forms a
single incoming cotangent `a*da_out + b*db_out` for `m`. The ordinary
product rule then differentiates `m` once. This also shares subproducts
of different monomials. It needs no hand-coded spherical harmonic
formula.

The [pre-AD rewrite][basis] sorts factor identities and splits the
sorted sequence into alternating factors. For `x*x*y*y` this exposes a
square. It requires at least two stores, coefficients that can be kept as
single normal constants, a common total degree from 4 to 16, and at
most 512 terms. The matcher rejects products of two sums. A cost test
requires the estimated reverse multiplication count to decrease.
[VTC supplies the eligible output indices][vtc41] in the specialized
signature only for reverse mode with fast math and without strong zero.
Only discarded write-only primal outputs qualify. The separately
launched forward kernel is unchanged. Regrouping the copy used for AD
can still change derivative rounding, overflow and underflow.

Several columns can also use the same sum or difference of two
monomials. For example, `a*m - a*n` and `b*m - b*n` can share
`m - n`. [Compare the magnitudes of the original constants][pairs]
exactly and account for both signs. Restrict the search to columns
of at most 32 distinct monomials. Choose disjoint pairs in order of
decreasing reuse, and emit each expression at its first use to limit
register lifetimes. On [288 synthetic projections](kernel-results/basis-pairs.csv),
the number of `arith.mulf` operations in the primal copy fell from
8,664 to 7,788. In the resulting pullbacks the count fell from 16,152
to 16,056. All 1,008 coordinate gradients matched the reference, with
6,048 exact nonzero coefficients.

### Reusing parts of different powers

An inexpensive way to build `x²y²` on its own is to square `xy`.
If other columns already require `x⁴` and `y⁴`, both `x²` and `y²`
are available. Their product saves `xy` and its two contributions
to the reverse pass. The [split planner][halves] considers this
choice across the full set of output columns.

Work down from the highest degree. For degree `d`, consider at most
`d` ways of dividing the sorted factors into two halves of equal or
nearly equal size. Use a cyclic window and its complement. This
preserves the depth of the initial product tree. Drop the least
reusable halves first, provided every product retains a legal split.
Prefer a square when several choices remain.

Changing the tree can prevent later simplifications. As a cost guard,
require at least 5% fewer estimated reverse multiplications than the
alternating-factor plan. Count two per active product and one per
literal scale. This is an empirical cutoff. A degree-eight projection
with only 2% estimated savings slowed down in FP32 at fixed launch.

In [1,128 synthetic examples](kernel-results/basis-halves.csv), the
number of multiplications in the **generated derivatives** fell from
76,210 to 71,744. It decreased in 418 examples and stayed the same
in 710. Counts can still increase for other inputs. The profitability
test models the product rule before downstream compiler passes.

### Narrow coordinates

The [operator change][wide-primal] extends FP16 and BF16 coordinates
to FP32 before forming powers for orders 4–10. It rounds the result
at each original output store. This changes forward arithmetic. A
separate [compiler change][boundary] lets the matcher see the FP32
polynomial between those conversions in the copy used by AD. It
retains both boundaries and the original final rounding mode. The
final truncation must have only one user. Expressions that form
powers in narrow precision are ineligible.

The [480 narrow tests](kernel-results/basis-widened.csv) check the
boundary casts as well as the polynomial. The matcher transformed
432 cases and preserved 48 controls. Exact arithmetic checks the
algebra between casts. The numerical tests exercise the actual
rounding at both boundaries.

## Checks independent of the timing inputs

* Explicit address enumeration covered 4,096 seed layouts. The proof
  eliminated 2,290 disjoint cases and retained 1,294 read aliases and
  512 repeated reads.
* On 3,900 clipped layouts, the number of nonempty disjoint cases
  proved safe went from 1,126 to 1,822. All 1,714 conflicting cases kept
  the atomic update. Of 364 empty domains, 56 simplified both before and
  after this change. None of those domains has an active writer.
* The exact coefficient check covers 156 power chains and 640 product
  sums. With the opt-in it shortens 606 examples. Without it all 796
  keep their arithmetic counts. Exact polynomial identities say
  nothing about floating-point error, so each benchmark also checks
  numerical results with the original tolerances. See the [proof
  counts](kernel-results/proofs.csv).
* A separate [projection test](kernel-results/basis.csv) covers 360
  synthetic FP32 and FP64 programs. The compiler regrouped 312 and left
  the other 48 unchanged. All 1,260 component pullbacks match exact
  differentiation of the original expressions.
* For EquiTriton we also expanded the actual forward TTIR at 131,072
  rows, differentiated its polynomials with rational arithmetic and
  compared every coefficient to the pullback TTIR. This checks the
  entire coordinate gradient for arbitrary upstream seeds, including
  the association between seed columns and forward outputs. Across
  five compiler versions in FP32 and FP64 plus the final high orders
  in FP16 and BF16, the [154 pullbacks](kernel-results/expressions.csv)
  matched all 462 coordinate polynomials. This checks algebra over the reals for the
  captured coefficients. It omits rounding, overflow, denormal handling
  and signed zero.

[delay]: https://github.com/EnzymeAD/Enzyme-JAX/commit/1e28488c55ee5467c0ed57dc3e73139eb8ac10ad
[basis]: https://github.com/EnzymeAD/Enzyme-JAX/commit/55b5dd7c359d4f73dae290bbda960ba18dcc631d
[vtc41]: https://github.com/EnzymeAD/vtc/commit/385f6d9ccf8018214bf1cb79c8fdaeaba68524f6
[tape]: https://github.com/EnzymeAD/Enzyme-JAX/commit/14b5c9bc1e72a29e16fd06e1ab3a627f29893f89
[seeds]: https://github.com/EnzymeAD/Enzyme-JAX/commit/0167bf2376a9a332f655d2384185c17e03e4cb22
[reciprocal]: https://github.com/EnzymeAD/Enzyme-JAX/commit/28911d50f81419afe56c0c7a7e41bc0a8dd9928c
[fp64]: https://github.com/EnzymeAD/Enzyme-JAX/commit/4924496117c58a609cc43ce5a7b018115e67cb6f
[unroll]: https://github.com/EnzymeAD/Enzyme-JAX/commit/239bdb3c2a27e8bbed55262c03a30c4d8d25548b
[reuse]: https://github.com/EnzymeAD/Enzyme-JAX/commit/ff0f9a92709cc47508c1ec792bd586d115bf12e2
[widen]: https://github.com/EnzymeAD/Enzyme-JAX/commit/1a5fe74606fa25273b6b5ed6815d0d2fc1864790
[square]: https://github.com/EnzymeAD/Enzyme-JAX/commit/683a9d9bff0bed9d8e2af886b5754d43b1f8ebbe
[sync]: https://github.com/EnzymeAD/Enzyme-JAX/commit/643fe8759591594901d0cb8b379fe539eb95a82c
[mask]: https://github.com/EnzymeAD/Enzyme-JAX/commit/f34506e0a19204edeffee84fe73961dd6f25b0a2
[partner]: https://github.com/EnzymeAD/Enzyme-JAX/commit/31b986aeb210a7a9ddc7d46a6bf585772fa2546e
[coefficients]: https://github.com/EnzymeAD/Enzyme-JAX/commit/06d4dc1a9b4bc00a5f263441e45eddd53fdc23b0
[repeat]: https://github.com/EnzymeAD/Enzyme-JAX/commit/32615a017b5169898594260504b5177b90d2d255
[bounds]: https://github.com/EnzymeAD/Enzyme-JAX/commit/5fd2d7db4753061ed0e6fbf9a529c5ad4ed83928
[saved]: https://github.com/EnzymeAD/Enzyme-JAX/commit/1a600e86eaceaf8afa5235a57123d4a5555518c0
[powers]: https://github.com/EnzymeAD/Enzyme-JAX/commit/f1f4e67fac3d947d9037991982b371506872cf77
[factor]: https://github.com/EnzymeAD/Enzyme-JAX/commit/44638d1eb24432c2569af180f337f7b0a9872b4f
[policy]: https://github.com/EnzymeAD/Enzyme-JAX/commit/2f36725b6e610f9aabb55fb81e987f050833ae56
[precision]: https://github.com/EnzymeAD/Enzyme-JAX/commit/7aed53ec00d5e26dd986233a8c673fabcf4aa07e
[causal]: https://github.com/EnzymeAD/Enzyme-JAX/commit/5d08ff67e71ae2f375476d8400038115c4d631b0
[guards]: https://github.com/EnzymeAD/Enzyme-JAX/commit/59b250912381b2596da88600eab17579164bfc64
[barriers]: https://github.com/EnzymeAD/Enzyme-JAX/commit/6b1f32c4520896c93834c447692b575b85e0487e
[rows]: https://github.com/EnzymeAD/Enzyme-JAX/commit/993c6cad77196d0dfb223c86258a1c40751ee4f1
[pairs]: https://github.com/EnzymeAD/Enzyme-JAX/commit/66a1613587d90d4cfe552f708814072826599a4d
[sweep]: https://github.com/EnzymeAD/Enzyme-JAX/commit/444b0c5e1c00086c150a1d9fe9771345f892a162
[discard]: https://github.com/EnzymeAD/Enzyme-JAX/commit/c1f314ab26a974d6dc7bfb5107299adb1b0cb838
[wide-primal]: https://github.com/vimarsh6739/EquiTriton/commit/58f08e646b118ba4ff3a28612d63ff9185a82a8b
[boundary]: https://github.com/EnzymeAD/Enzyme-JAX/commit/1d64dfe11a5e2ef60974aa436f2fac1fdb5418bd
[halves]: https://github.com/EnzymeAD/Enzyme-JAX/commit/53d7923e95a5c90a9ff279429daa85dab9d25735
[schedule]: https://github.com/EnzymeAD/Enzyme-JAX/commit/7a299890aa4c0d46f5c4255bdeba60b5ae86e8ef
