# FlagGems kernel inventory

Reference [flagos-ai/FlagGems at eac28f879](https://github.com/flagos-ai/FlagGems/tree/eac28f87909f6412523c8d78fed3888f9e035b56).
The two submodules share [the fork](https://github.com/vimarsh6739/FlagGems/tree/vtc).
The initial integration used [VTC dev32](https://github.com/EnzymeAD/vtc/tree/4285e412ddd5d7c96813331fc5f243e957b9c423).

## Optimization progress

The [dev42 baseline](performance.md) records 2,018 validated pairs before
caller changes. Work continues on [optimize/flaggems](https://github.com/vimarsh6739/vtc-bench/tree/optimize/flaggems).

* Division now uses small reverse tiles while retaining the persistent
  forward. This removes spills from the six flat, general and in-place
  cases. The activity tests cap each grid at two programs to force
  multiple iterations and a fully masked final tile.
* Hadamard now differentiates the unmodified upstream kernels directly.
  All thirteen division and Hadamard cases passed two timed repeats on
  both profiles. See [the timing notes](performance.md#caller-changes).

* Smaller reverse programs reduce spills and the size of the loop cache
  for the two tiled ORMQR kernels, igamma, in-place igamma, gammainc,
  polygamma zeta, psi and zeta. All 112 paired reruns passed, including
  adjacent specializations that retained their original schedules.

* A third group adjusts the reverse schedules for batched products,
  convolution, normalization and igammac. Several autotuners now pass
  the upstream candidates and keys to VTC directly. See [measured
  improvements and regressions](performance.md#caller-changes).
  The shared normalization tests passed 44 cases and skipped 19.
  The three known exact-bit FP32 pitched-row RMSNorm assertions still
  fail on widths 512, 576 and 640. Those cases use the unchanged short
  path. Independent FP64 checks gave at most 1.05e-7 relative L2 and
  1.58e-7 normalized peak error. The assertions remain enabled.
* A trial halving the chunk width of the large special log-softmax
  pullback changed the reduction order and produced normalized peak
  error 1.1722e-5 against the 1e-5 bound. It was rejected. The selected
  launch changes only the number of independent rows.

* The [fourth caller update](performance.md#caller-changes) covers
  convolution and attention tiles, linear algebra, sparse operations,
  renormalization, dropout, interpolation, matrix exponentials,
  inverse hyperbolic functions and real and complex moments. All 448
  repeated pairs passed after correcting the packed linear and FP32
  sparse softmax schedules. The [full dev42 rerun](performance.md#caller-changes-measured-together)
  passed all 2,018 pairs. Geometric mean speedups were 1.2255× dense
  and 1.2200× tail over the original generated single kernels.

* The compiler pilot covered 385 cases per profile. The initial 770
  comparisons exposed an intermittent FP32 scalar-bias failure, also
  present on dev42. Repeated accumulation of 8,192 values in one global
  address exceeded the 3e-6 FP64 relative L2 criterion on 9 of 200
  identical dev42 launches. Supplying the launch's zero stride to
  [the address analysis](https://github.com/EnzymeAD/Enzyme-JAX/commit/87109fb44d94d573700bb1bf9dd2891c91846e09)
  reduces the tile before the shared update. Both profiles then passed
  200 repetitions each. No error criterion changed.
* [Four further caller changes](performance.md#caller-choices-after-the-compiler-pilot)
  address packed Cartesian products, cuDNN batch norm, static transpose2d
  and the diagonal incomplete-gamma pullback. The last uses forward AD for
  a VJP. The source ledger still identifies the original integration
  commits.

* [Additional launch tests](performance.md#follow-up-checks-with-the-compiler-candidate)
  cover addbmm, sparse row sums, permutation and the online log-softmax.
  The latter exposed a cancellation error in the running maximum even
  at the original tile width. Explicitly detaching only the stabilizer
  passed all 192 checks. The full upstream tolerances remain in force.

* The [full compiler pilot](performance.md#full-compiler-pilot-and-follow-up-checks)
  passed 2,018 pairs. All four cases with a slowdown over 10% were
  revisited. Their follow-up times fell below the original VTC times.
  The next batch covers attention, moments, convolution, interpolation,
  margin loss, pooling, matrix products, sparse operations, scalar sums,
  scans and in-place renormalization. The compiler changes passed 173
  Triton lit tests and 235 raw VTC tests at this point.

### Frozen batch normalization and Triton thread locality

The NVIDIA pullback of `batch_norm_no_update_kernel` on dev42 failed to
compile for shape `(4, 8, 8192)` with a 4 by 2048 tile and eight warps.
A smaller independent [affine example](locality_probe.py) reproduces the
failure without FlagGems. Each program should reduce the weight and bias
contributions over its four rows and all column chunks. Triton
`3.9.0+git5155a9a3` aborts the pipeline in
`TritonGPUOptimizeThreadLocality` on SM120 with `PassManager::run failed`
for both 2048 and 1024 columns. This appears to be a downstream layout
pass issue. The precise cause is unconfirmed. The selected caller keeps
the original 4096-column partition. The same probe passes all three
FP64 gradient comparisons with that width.

```sh
python benchmarks/flaggems/locality_probe.py --block-n 4096
python benchmarks/flaggems/locality_probe.py --block-n 2048
```

### Static bounds on pointwise recurrences

When an outer grid-stride loop runs a runtime number of visits to the
two gammainc recurrences, Enzyme reports that `memref.alloc` cannot prove
a constant upper bound for the Triton tape length. This is a loop bound
limitation. A small reverse tile hits the grid limit sooner. The caller
now increases the tile at that limit and keeps one visit per program.
The FP32 path now uses a diagonal JVP with a centered continued-fraction
ratio. It keeps the same grid cap and avoids the reverse cache. Other
precisions still use combined reverse. The ordinary forward retains the
original ratio. To exercise the cap, run the test below.
For the original failure, use a tile of 32 with 527 elements and a grid
of eight, passing runtime `tiles_per_cta=3` and `one_tile_per_cta=False`
to the generated reverse. Specializing the trip count at launch could
avoid the tile increase.

```bash
(cd flaggems-vtc && PYTHONPATH=src python -m pytest -q --quick tests/test_vtc_aliases.py -k special_gammainc)
```

## Validated scope

[Validated integrations](integrations.csv) gives each operator's exact source
path, line, hand-written counterpart, full fork commit and any primal changes.
The current checkpoint contains 911 FP32, 28 FP16, 2 BF16 and 68 FP64 tail comparisons. Both checkouts
passed independent FP64 checks. The 692 one-to-one backward comparisons
are the primary group. 305 comparisons include multiple launches, replay or additional
GPU work that requires a full-step comparison. 10 comparisons include the forward and a seeded VJP together. Two GLU cases compare value and tangent jointly.
Counting shared primals once, the cases exercise 776 distinct differentiated
definitions. These include 774 static definitions and 2 runtime templates. The long dot has two stages, and a weight-normalization path
has three. Mean MSE and mean Smooth L1 also each use two stages.
Nansum and nanmean each have a two-stage global route as well.
Each of these full chains has one handwritten comparator.
The CLI and timing scopes are in the [runner guide](README.md).

### Validation evidence and remaining work

The [validation snapshot](validation.csv) contains one paired tail result
per case, using each case's default precision and seed 42. It aggregates
checks at successive commits. Of 1,009 records, 772 used a clean fork
checkout and 237 were tested before the operator commit. The frozen
tree was clean throughout. For each record we rechecked input identity,
device and software agreement, the current launch manifest and the
original error thresholds. The L2 and Linf columns give the maximum
relative L2 and peak-normalized absolute error over outputs and derivatives
for the corresponding checkout. No performance ranking follows from
these checks. Reproduce from the pinned commits with the runner guide.

All 819 reviewed comparison candidates now have a decision. The 43
blocked definitions comprise 30 missing external reverse rules, four
atomic update paths, three custom scans with external math, two active
bit operations, two loops with external math and two subgradient
differences. See the [individual reproductions](blockers.csv).
The denominator covers reviewed pairs, not every floating-point kernel
in the repository. Hardware-specific overrides, algorithms requiring
different multi-stage comparators, and aliases without an independent
derivative remain separate. In particular clone, ravel and tensor-driven
reshapes often return only a host view in reverse. Their GPU denominator
would be zero in an isolated backward comparison. The two runtime
templates belong to the validated total and are additional to the static
AST count.

The optional reduced-precision sweep stopped after seven full batches
at [the earlier pin](https://github.com/vimarsh6739/vtc-bench/commit/e781f98).
524 of those 525 FP16 pairs passed. For the one exception,
`logsumexp_wide`, the frozen gradient relative L2 is 0.0026492 on the
tail and 0.0020144 on dense FP16. In BF16 it is 0.025177 and 0.022482.
The generated gradients pass all four with relative L2 at most 0.00165.
The original backward subtracts the rounded saved output before promoting
to FP32 and rounds the exponential before multiplying the seed. This is
a likely source of precision loss. Keep the passing default FP32 case.
Report both low precisions as unavailable for paired timing. Inspect
both workers with the command below. No exhaustive low-precision claim
is made.

A clean [timing checkpoint](https://github.com/vimarsh6739/vtc-bench/commit/7834edb)
at [fork 3f9abc365](https://github.com/vimarsh6739/FlagGems/commit/3f9abc3650e4363332aa5e4d868cf49fd1ef9e11)
produced matching scopes and finite VTC / handwritten ratios on all
ten smoke cases. The following commands reproduce those runs.

```bash
python benchmarks/flaggems/precision_issues.py --op logsumexp_wide
python run-benchmark.py flaggems --op fmod_ts arccosh_flat dropout addr_inplace embedding_renorm_row renorm_scale put_inplace_layout cumprod_axis_long prelu_shared --replays 5
python run-benchmark.py flaggems --op cartesian_prod_generic --config dense --replays 5
```

The unit is one source definition. Rank, shapes, dtypes, launch settings,
activity combinations and grid specializations are configurations. For
`@pointwise_dynamic` the scalar JIT definition identifies the operation.
Its generated tensor kernel is the entry point for differentiation.
Device helpers, backend overrides, explicit derivatives and primal definitions
are counted separately. A source match still needs a launch and numerical
checks before it counts as validated.

The CSV is the per-kernel progress table. Its source locations refer to the
frozen tree. A pipe separates alternative or additional handwritten entries.
The exact launch sequence and generated kernel names are saved by the runner.
For example, replication_pad2d uses one of two interior copy kernels and then
an edge scatter. The dense and strided variants of addcmul have different
primal definitions, so each has a row. The 1D reflection no-padding branch
likewise has its own copy kernel. In contrast, changing a block size or
activity set does not create another definition.

The host has RTX 5090 GPUs. The upstream import reports no device-specific
specialization for this model. Check the actual dispatch before including a
vendor implementation. Compiler work and performance tuning were deferred during integration.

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

### Per-definition decisions

[Coverage ledger](coverage.csv) joins every frozen source to the
[manual review](reviews.csv) and the checked launches in
[integrations.csv](integrations.csv). The review records 1,339 definitions
in 496 generic and CUDA families with a possible derivative, host callback
or alias. All entries carry the frozen path and line even when a later
patch deletes a manual definition.

| Status | Definitions | Meaning |
| --- | ---: | --- |
| validated | 776 | Actual differentiated source exercised against FP64 |
| comparator | 452 | Handwritten side of a validated comparison |
| blocked | 43 | Reproduced a limitation on the actual primal |
| candidate | 0 | Review queue of potential additional pairs |
| separate | 21,994 | Other roles or blockers documented per definition |

The reviewed comparison set of 819 includes 776 validated definitions,
43 [reproduced blockers](blockers.csv) and 0 open candidates. It includes
matching generic and CUDA entry points. Separately tracked stages, device
helpers, unpaired entries and other backends can yield more comparisons
when their contracts and dispatch are established. A single definition
can serve both roles. For example GLU backward is also the primal of
a JVP. Such a row counts once as validated.

* `observed` identifies comparators verified at runtime. `explicit` is a
  source-level match, `reuse` a self-adjoint or repeated implementation,
  and `unique` or `family` a file-level lead. A pipe separates related
  definitions. A host function is marked with `@`.
* The separate group includes backend overrides, helpers, generators'
  support code, independent derivative implementations and unpaired
  entries. Unpaired means the review found no direct match. It does
  not establish that a mathematical derivative is unavailable. The
  candidate count excludes these rows.
* Run `python benchmarks/flaggems/coverage.py` after changing either
  ledger. Pass `--check` to check reproducibility without writing.

## Upstream checks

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

The 1D padding group passed 191 tests, including crops and complex inputs.
The triangular kernels passed 73 tests, including large and strided launches.
Preserving all supported ranks required splitting large matrix-tile counts
across CUDA grid axes y and z. In 2D reflection, BF16 atomics on repeated
indices caused errors as large as 0.0078125 near cancellation. The original
gather backward uses an FP32 accumulator. Widening the linear gather for
reverse and narrowing once fixed all 11 applicable tests. The 31 skipped
cases are hardware specific. The 3D reflection test uses unequal padding
in each direction to verify that the depth-first backward and width-first
forward argument orders produce one mathematical mapping.

Besides log1p, the upstream BF16 bitwise tests for addcdiv (broadcast scale)
and erf (bit_exact, autograd, non_contiguous) check the rounding of
intermediate results in an ATen chain. Five assertions across three operators
remain different. We kept their original comparisons and added FP64 cases
in the fork. Run these from the VTC checkout with its src on PYTHONPATH.

```sh
python -m pytest -q --quick tests/test_{log1p,addcdiv,erf_backward}.py
python -m pytest -q --quick tests/test_{log1p,addcdiv,erf_backward}.py -k 'fp64 or opmath'
```

## Reference discrepancies

Run `python benchmarks/flaggems/reference_issues.py` from the parent repo.
For a row [0, 1, 2] resized to width five, ordinary nearest returns
[0, 0, 1, 1, 2]. Nearest-exact uses pixel centers and returns
[0, 0, 1, 2, 2]. With upstream weights [1, 2, 4, 8, 16], CPU FP64
autograd returns [3, 12, 16] and [3, 4, 24] respectively.

| Frozen FlagGems API | Forward | Handwritten gradient | Consequence |
| --- | --- | --- | --- |
| _upsample_nearest_exact1d | Ordinary nearest | Nearest-exact | The derivative is for a different gather when indices differ. Keep the independent ATen contract separate. |
| _upsample_nearest_exact2d | Ordinary nearest | Ordinary nearest | The pair agrees internally but differs from the requested nearest-exact operation. |

Use integer scaling in these two benchmark cases, where all three agree.
The small reproducer tests the nonintegral case separately to keep the
discrepancy visible. This is an upstream convention issue.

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

* `python benchmarks/flaggems/reproduce.py while` fails with
  `could not compute the adjoint for this operation ... scf.while`.
  The matching `for` case passes the FP64 check. This missing reverse
  rule affects upsample_nearest1d, 2d and 3d and the nested plane loop
  in _upsample_nearest_exact2d. A counted grid-stride loop preserves
  the order, launch sizes and original tuning. Carrying the tile offset
  can also fail with `cannot prove a constant upper bound for Triton
  tape length`. The CUDA launcher assigns at most four planes per
  program. An opportunity is to infer that bound or rematerialize
  affine offsets from the induction variable.
* The 1D and 2D nearest kernels wrap a partial last tile to the first
  pixels via modulo arithmetic. Redundant writers store identical
  forward values. They do not define a unique reverse contribution.
  Masking both accesses on the last tile is a caller-side correction.

* `python benchmarks/flaggems/reproduce.py carried` shows the dynamic
  bound failure. The `bounded` control passes. The `nested` reproducer
  fails with `unsupported Triton tape element type memref<?xtensor<32xi32>>`.
  A bounded outer loop still needs the inner index vector for reversal.
  The exact 2D resize kernel had a 256-element version of this failure.
  Flattening the two grid-stride loops preserves their visit order. This
  is an opportunity for rematerialization or nested loop storage lowering.
* The original CUDA nearest 2D backward assigns each input a fixed-order
  interval sum. It also accepts size and scale combinations that need
  not describe the forward gather. Replacing the standalone callback
  directly passed the accuracy tests but failed both exact repeat checks
  on 37 × 41 → 13 × 17 cotangents. Reordered atomic adds changed results
  by up to 9.54e-7. The raw `nearest2d_primal_vjp` comparison uses the
  real clamped gather. The deterministic ATen helper remains separate.
  A compiler transformation that inverts monotone scatter indices and
  assigns one reduction per source element could address this limitation.
  The same change could remove the widened scatter's initialization cost.

### Resize and fused RMSNorm

All six resize comparisons use one derivative launch per arm. The 1D
and 2D nearest-exact comparisons use integer enlargement, where both
rounding conventions agree. In 1D the raw VJP is also checked against
the actual nonintegral primal. Ordinary nearest in 1D and 3D shares the
original tuning configurations and heuristics. Every trial resets its
own shadow. The reverse of these linear maps can run at zero without
saving a primal tensor.

The six nearest-exact test files had 70 passes. Ordinary resize had 965
passes and seven skips with the experimental direct 2D replacement, plus
the two deterministic mismatches above. The final separate entry passed
the three raw checks and both original deterministic tests. Rechecking
ordinary 1D and 3D backward including a wide grid gave 31 passes, two skips.

For fused RMSNorm the existing autograd node knows both epsilon and
the true reciprocal RMS. Reuse that output for unweighted and
specialization-matched weighted pullbacks. With active half or BF16
weights, use combined reverse on FP32 weights for shared accumulation.
An independent standalone ATen callback accepts arbitrary statistics and
does not receive epsilon. It cannot make the same saved-output promise.
The autograd path and the benchmark explicitly select VTC. All 49 quick
tests passed with 18 skips, including the three weighted activity sets.

```bash
# From flaggems-vtc with its src on PYTHONPATH
python -m pytest -q --quick tests/test_upsample_nearest{,_exact}{1,2,3}d{,_backward}.py
python -m pytest -q --quick tests/test_fused_rms_norm.py tests/test__fused_rms_norm_backward.py
```

### Saved pointwise results and short RMSNorm

The separate ATen helpers for sqrt, rsqrt, reciprocal, sigmoid and tanh
accept just the result and cotangent. Their autograd nodes can also rely
on a saved result for version checks. VTC requires the original input.
The benchmark supplies it directly from the raw forward, and requests
reuse of the actual result on a matching contiguous specialization. This
adds no tape to an autograd node. Each fork test checks strided seeds,
zero, repeated execution and mutation against FP64. Native Triton exp2
replaces the external sigmoid exponential because the latter produces
`no reverse derivative for external function __nv_exp2f`.

The short-row RMSNorm pullback uses the existing statistic for matching
inputs and combines forward and reverse after densifying pitched rows or
promoting low precision operands. The widened specialization matches the
opmath precision of the original backward. It avoids rounding the
cotangent at the cast before multiplying by the weight. Half and BF16
tests compare with a real-valued FP64 RMSNorm before rounding once.

Three FP32 `test_rms_norm_pitched_rows` assertions require identical bits
for weights across two launches, including the contiguous control. The
VTC kernel uses atomic adds across rows. Differences reached 1.91e-6
while independent FP64 checks passed. The 35 other quick tests passed,
with 19 skips. The original exact checks remain in place. A deterministic
reduction over programs would also help nearest resize. The unfused
handwritten RMSNorm backward has three launches including the final sum.

```bash
python -m pytest -q --quick tests/test_{sqrt,rsqrt,reciprocal,tanh,sigmoid}.py
python -m pytest -q --quick tests/test_rms_norm.py -k 'pitched_rows or vjp_tail'
```

### Reduction chains and matrix updates

* The width-4097 RMSNorm loop and the middle-axis ATen weight norm
  failed with `'memref.alloc' op Triton tape exceeds the scratch offset range`.
  The compiler sees an overly large bound for the dynamic trip count.
  The RMSNorm width is already a tuning key. Specializing it, or the
  two reduced extents for the middle-axis kernel, makes the actual
  bound visible. Restore the runtime extent in either kernel and run
  the commands below to reproduce. Bounded loop storage and rematerializing
  indices are compiler opportunities.
* `wn_first`, `wn_middle` and `wn_last` are the single-kernel ATen
  weight norm paths. The original saved statistic is passed to reverse
  only on a matching specialization. The split path for large last-axis
  reductions is a different comparison. Its original backward is one
  kernel. `wn_split` recomputes two intermediate buffers inside backward
  and chains the three VTC pullbacks. The last one accumulates into
  the input shadow written by the first. No new forward state is saved.
  The JSON records the two recomputation launches separately and
  includes them in the backward timing. The four paths passed all 21
  targeted tests including tails, long rows and repeated seeds.
* Below 4,096 elements, `dot` has a single primal and reverse. For
  `dot_staged`, the second kernel only sums partials. Its reverse can
  run at zero and provide the seeds of the original first kernel. The
  forward materializes unit strides for slices. Default FP32 opmath
  is preserved and the standalone FP64 callback has a wider specialization.
  The dot files passed 21 tests with one backend skip.
* `addr` differentiates all three operands. The affine input does not
  affect the Jacobian, so its missing value can be zero. All 18 quick
  tests passed including the updated launch census. The FP16 path
  has one generated arithmetic kernel plus four initializations and
  six casts. A mixed-precision shadow independent of the primal storage
  type could reduce that overhead.

```bash
python -m pytest -q --quick tests/test__weight_norm.py tests/test_dot{,_backward}.py tests/test_addr.py
python -m pytest -q --quick tests/test_rms_norm.py -k 'vjp_tail or empty_rows or compact_fallback or operator_contract_rms_norm_forward'
```

### Weight normalization interface

`weight_first`, `weight_middle` and `weight_last` cover a second
implementation, distinct from the ATen kernels above. The interface
uses combined reverse, since the independently tuned reduction may
choose a different tile than the forward. Every masked load in a
reduction has an explicit zero and each tuning trial receives freshly
reset shadows. The middle-axis loop exposed the same scratch offset
limit. Its two reduced dimensions now specialize the loop bounds.
The three additional FP64 autograd tests per dimension use nonuniform,
zero and repeated seeds in FP32, FP16 and BF16. Eleven targeted tests
passed initially and the remaining three middle-axis tests passed
after specialization. The interface only supports the two end axes.
The VTC wrapper diagnoses invalid axes explicitly, where the frozen
function would return uninitialized memory.

```bash
python -m pytest -q --quick tests/test_weight_norm{,_interface}.py
```

### Products, shrinkage and softmax

* `mv`, `addmv` and `addmm` preserve forward tuning and the original
  fixed backward tile sizes. Static reduction widths bound the reverse
  loop. The affine bias is absent in the derivative API, so it is evaluated
  at zero. The FP64 derivative schemas require wider arithmetic than the
  default forward. For addmm this uses an explicit full-precision product
  reduction in a separate primal specialization. The ordinary product
  still uses IEEE dot. The updated FP16 profiler test counts one generated
  arithmetic kernel, four initializations and six copies or conversions.
* A zero-width inner product has a nonempty bias derivative. VTC rejects
  a no-need binding with `requires disjoint CUDA tensor storage` when an
  argument has a null storage pointer. An explicit fresh output and
  private seed allow the same reverse to run. This is a caller-side
  fix. The matrix-vector suite had 46 initial passes. The empty case and
  two profiler tests with empty traces passed separately. Addmm passed
  27 selected tests, then its new empty-product regression.
* Hardshrink now masks the closed interval. The frozen forward dropped
  NaN to zero while its derivative passed the seed through. CPU ATen
  preserves NaN and propagates the seed. Both log-sigmoid definitions
  select the same sign branch for both terms to get the right derivative
  at zero. The CUDA empty-buffer route differentiates the pointwise
  primal. Nonempty independent buffers have a different schema. The
  dual-output variant differentiates the input and treats the auxiliary
  buffer as passive. These files passed 25 tests with two skips.
* Softshrink keeps the output-dtype comparison at threshold boundaries,
  including the FP64 standalone schema. The strided path uses the library's
  layout kernels. The 167 applicable tests passed. Softplus masks the
  unselected exponential to prevent overflow. The raw VJP covers nonzero
  beta. The separate ATen call can prescribe a finite answer at zero
  despite an infinite primal, so its independent API remains intact.
* Softmax and log-softmax each have two primals. Their ATen derivatives
  take only the result. Raw VJPs use the real logits and matching saved
  result, the original heuristic and strong zero for masked infinities.
  The log-softmax inner loop exposed the same scratch bound error as
  RMSNorm. Specializing N sufficed. All four passed direct FP64 checks
  and 45 tests passed with four skips, including ties and repeated seeds.
  Both CUDA log-softmax cases use the same short-row hand-written kernel.

```bash
python -m pytest -q --quick tests/test_{mv,addmv}.py
python -m pytest -q --quick tests/test_addmm.py -k 'backward or out_beta_zero or broadcast_bias or vector_bias'
python -m pytest -q --quick tests/test_{hardshrink,hardshrink_backward,log_sigmoid,log_sigmoid_forward,log_sigmoid_backward,log_sigmoid_forward_backward}.py
python -m pytest -q --quick tests/test_{softshrink,softplus,softshrink_backward,softplus_backward,softmax,log_softmax}.py
```

### Activations, products and losses

* ReLU is idempotent. The retained result is a valid point for its VJP,
  including the closed nonpositive half line. The primal preserves NaN
  like ATen. ELU tests the input-based schema with input scale one. The
  frozen positive branch multiplies by input scale even though ATen does
  not. Result-only and out schemas have separate contracts. CELU likewise
  uses the out-of-place input. Logit splits the log ratio to avoid overflow
  and uses strict clamp comparisons at the two endpoints. 99 tests passed.
* Addbmm keeps all eight original configurations. Its VJP specializes the
  batch and inner extents, clears active shadows for each trial and permits
  empty products. 20 tests passed including the one-arithmetic-launch
  assertion. Initial tuning took over ten minutes here.
* Cos uses full-precision arguments for FP64. Its dispatch test observes
  the generated kernel. Sin uses native Triton math, copying an unaligned
  seed through FlagGems to avoid a hidden binding clone. Recursive higher
  derivatives remain separate. Cosh retains its size buckets. The raw
  acosh case covers the real smooth domain. Expm1 takes the original
  input and matching result.
* The trigonometric tests had 636 passes, one skip and two exact ATen
  failures in `test_native_low_precision_cos_rounding`. ATen rounds cosine
  before multiplying the seed. Differences affected 49/257 FP16 and
  59/257 BF16 values, with respective peaks 0.001953125 and 0.0078125.
  Both precisions passed the separate `test_sin_single_rounding_fp64`
  on the same inputs. The exact comparisons are intact.
* MSE and Smooth L1 have pointwise and reduced cases. For a scalar
  seed, pull back the linear terminal sum at zero and feed its shadow
  to the partial reduction VJP. This avoids retaining any partials.
  For an elementwise seed accepted by the standalone reduction schema,
  one-element tiles provide a separate contribution per element. The
  standalone Smooth L1 divisor precedes broadcasting. The CUDA zero-beta
  schema at an exact tie returns NaN while the primal absolute value's
  VJP gives zero. That special independent callback is outside the
  positive-beta comparison. The raw entry rejects beta zero. All 183
  Smooth L1 tests passed after separating that contract.
* Soft margin uses the same sign predicate in both terms at zero. Its
  standalone backward accepts a full tensor of seeds. Compare unreduced
  scores. BCE covers weighted and unweighted elementwise and atomic-sum
  primals, with passive labels and weights. Use interior probabilities
  for a true input VJP. ATen prescribes an independently clamped denominator
  near the boundary. A private seed and zero scalar are required for the
  atomic sum. The BCE files and the two sine FP64 tests passed 38 tests.

```bash
python -m pytest -q --quick tests/test_{relu,elu,elu_backward_out,celu,celu_backward,logit,logit_backward,addbmm}.py
python -m pytest -q --quick tests/test_{acosh,expm1,cos,cosh,cosh_backward,sin,sin_backward}.py
python -m pytest -q --quick tests/test_{mse_loss,mse_loss_backward,smooth_l1_loss,soft_margin_loss,soft_margin_loss_backward,binary_cross_entropy,binary_cross_entropy_backward}.py
```

### Unmodified external calls and loop scratch

[Blockers](blockers.csv) records the affected source, expected result,
actual diagnostic and command. The external-call probe checks each
original FP32 primal against FP64 before differentiating. The 11 failures
span acos, asin, two atan implementations, atan2, atanh, tan, sinh and
three pow forms. Each needs a reverse rule for the named libdevice call.
Native exponential and libdevice tanh controls pass. Preserve domain,
signed-zero and precision semantics when considering a compiler rewrite.

A 128-element product recurrence with a runtime trip count fails at
`memref.alloc` with `Triton tape exceeds the scratch offset range`.
The static version passes FP64. A sum-of-squares control passes both
ways. The online log-softmax reproducer has the same runtime failure.
Its static version compiles but misses the small reproducer's pointwise
tolerance on 1/128 elements (absolute 9.14e-7, relative 2.30e-6).
The actual log-softmax cases pass the common independent norm checks.
These point to reverse storage bounds for loop-carried values and a
separate numerical investigation. No compiler changes are included.

```bash
python benchmarks/flaggems/external_calls.py all
python benchmarks/flaggems/external_calls.py atan2_kernel
python benchmarks/flaggems/reproduce.py atan2
python benchmarks/flaggems/reproduce.py product_runtime
python benchmarks/flaggems/reproduce.py product_static
python benchmarks/flaggems/reproduce.py rms_runtime
python benchmarks/flaggems/reproduce.py stream_runtime
python benchmarks/flaggems/reproduce.py stream_static
```

### Linear reductions and permutations

* Generic full sum and mean each use two primal kernels. Each pullback
  evaluates a linear kernel at zero, without saving partials. Dimension
  overloads use the selected primal and the actual grid and compile-time
  settings returned by LibEntry. No input tensor is retained. A permutation
  view inverts multi-axis compression. The mean vectorized path starts at
  K=1024. Standalone mean_backward and vendor forward hooks are distinct
  entry points. The comparisons use the generic autograd nodes.
* All nine comparisons passed. In the complete quick test files 255
  tests passed and 563 were skipped. Three large mean forward tests ran
  out of device memory when building the FP64 reference. All four
  large-inner-dimension cases passed on rerun with the CPU reference.
* Channel shuffle and the two flipud kernels normally use another
  invocation of the forward with inverse parameters. The reference picks
  the dense inverse for a contiguous seed even on a transposed flipud
  input. Narrow copy differentiates the actual subset selection, leaving
  every unselected coordinate zero. A non-dense or misaligned seed is
  packed with FlagGems. These tests first had 433 passes and one forbidden
  dispatch in narrow copy. After the packing and fresh-allocation fixes
  all 53 selected dispatch and gradient tests passed.
* Rot90 reuses the signed stride plan and existing autotuner. 60 tests
  passed, including the tiled and strided paths. Roll exercises four
  Triton definitions with the original normalized shifts. The large
  last-axis path needs at least 2^20 elements. CPU, high-rank and complex
  roll inputs have a separate host implementation. 38 tests passed with
  11 skips. The multi-axis profiler counts one generated kernel and two
  fills for the zero evaluation point and fresh gradient. A future
  compiler or runtime could remove the unused point and prove complete
  gradient coverage for permutations. Omitting initialization at the
  caller today would violate the zeroed-gradient promise.

```bash
python -m pytest -q --quick tests/test_{sum,sum_backward,mean}.py -k 'not large_innerdim'
python -m pytest -q --quick tests/test_mean.py --ref cpu -k large_innerdim
python -m pytest -q --quick tests/test_{flipud,channel_shuffle,channel_shuffle_backward,narrow_copy,narrow_copy_backward,roll}.py
python -m pytest -q --quick tests/test_rot90.py -k 'backward or invalid or test_rot90['
```

### BCE with logits

All four score kernels have separate entries. Inputs and labels are active
in the benchmark and each can be active by itself. Both weights are
passive and may broadcast. The unreduced VJP is one generated launch.
The autograd node also supports the two reductions through the original
sum and mean kernels. Replace libdevice log1p and exp with a compensated
native logarithm and a consistently signed exponential. When using
positive weights, keep the label costs separate so the target pullback
at a negative infinite logit does not subtract two infinities. Retain
the original indeterminate loss there.

The upstream BF16 tests compare to a sigmoid rounded before subtraction
and additional roundings for weighted products. In one run there were
154 passes and 82 failures (18 randomized cases and 64 boundary cases).
The exact count in randomized tests can vary. No comparison tolerance was
changed. All 135 independent tests passed, including the same 96 BF16
boundary configurations against FP64 autograd. Each sweeps all 65,536
FP16 bit patterns. Extra cases cover FP16, FP32, both single-activity
choices, simultaneous derivatives and signed infinities. These rounding
boundaries matter when exact ATen emulation is required.

```bash
python -m pytest -q --quick tests/test_binary_cross_entropy_with_logits{,_backward}.py
python -m pytest -q --quick tests/test_binary_cross_entropy_with_logits_backward.py -k test_logits_
```

### Triangular masks, pooling and interpolation

Six distinct lower-triangular primals share one manual backward. The
autograd node remembers the selected row, wide row or 2D launch plan.
The strided out variant has an explicit VJP with the same physical
output strides. No tensor tape is needed. The standalone schema that
accepts only the incoming gradient remains separately available.
The two upstream files gave 196 passes and 2 skips.

The two ordinary and three adaptive average pooling kernels differentiate
the window addresses used by the primals. Use the existing tuning choices,
resetting the gradient between trials, and accumulate overlapping windows
in opmath precision. The upstream group gave 189 passes and 14 skips.

On the frozen revision, a 4 × 4 plane of ones pooled with a 3 × 3
window, stride 2, zero padding, ceil mode and count_include_pad=True
returns [1, 2/3, 2/3, 4/9]. With a unit seed its last input receives
1/9. PyTorch FP64 gives four ones and 1/4. The extra right and bottom
positions are outside the explicitly padded plane. Bound the divisor
by its actual extent in the fork. The timing case uses ordinary windows
on which both sides agree. Reproduce with
`python benchmarks/flaggems/reference_issues.py`.

For 1D linear interpolation, share the scale and bias computation.
In the 3D variant, express the input-channel traversal as a counted loop.
For bilinear 2D, the forward uses modulo to wrap the final tile, which
duplicates output stores. This gives the correct value yet causes a
scatter VJP to count some pixels twice. Mask these duplicate stores.
Compare an independent first-order VJP with the exact 2× handwritten
kernel. The general deterministic, out and FP64 interfaces have separate
contracts. The interpolation tests gave 478 passes and 40 skips.

```bash
python -m pytest -q --quick tests/test_tril{,_backward}.py
python -m pytest -q --quick tests/test_avg_pool{2,3}d.py tests/test_adaptive_avg_pool2d{,_backward}.py tests/test__adaptive_avg_pool3d.py
python -m pytest -q --quick tests/test_upsample_{linear1d,trilinear3d,trilinear3d_backward,bilinear2d}.py
```

### Arithmetic, masks and exceptional values

* Add and both reverse-subtraction maps are affine. The autograd
  pullbacks use zero evaluation points and the original scalar scale.
  Add uses real storage views for complex data and a real scale. The
  explicit alias-returning add_backward entry is independent. Where
  differentiates the two data arguments under the original mask. The
  single active operand case costs one launch on both sides. With both
  active the reference launches twice. The runner records each scope.
* The real division route is real_div_tensor in mode zero. The
  true_div_func family wraps complex arithmetic. DivFunction and
  div_backward both use the VTC pullback of the real tensor kernel.
  On NVIDIA, native FP64 division replaces an opaque __nv_ddiv_rn
  in that mode. The FP32 correctly rounded intrinsic remains.
  Across add, rsub, where_backward and div_backward, 234 tests passed,
  five skipped and one upstream BF16 broadcast check failed. With
  inputs from test_div_vtc_broadcast_fp64 and seeds 0–5, all 96
  denominator gradients matched FP64 rounded to BF16. Rounding the
  intermediate operations as ATen does gave 50 different values.
* Logaddexp and logaddexp2 use a common ordering for the maximum
  and signed shift. This preserves the half-weight for equal inputs
  without assuming independent tie conventions for max and abs. Use
  FP64 opmath for double inputs so 16777217 and 16777216 stay distinct.
  The natural-log version now returns the infinite limit for equal
  signed infinities. Both VJPs retain the undefined gradients there.
  Empty broadcast reductions return zeros of the operand shape.
* Nan-to-num has a separate VJP for finite cotangents, including when
  x contains NaN or infinity. A selected constant masks its cotangent.
  The upstream node additionally requires NaN times zero to propagate
  a NaN cotangent even on replaced lanes. That policy is outside the
  derivative of the selection. Retain its independent general API.
* The latter three families had 111 passes, 72 skips and three BF16
  logaddexp2 broadcast differences against same-dtype autograd. The
  fixed-seed FP64 unbroadcast checks and both sets of activity and
  tie tests passed. No upstream numerical tolerance was changed.

```bash
python -m pytest -q --quick tests/test_{add,rsub,where_backward,div_backward}.py
python -m pytest -q --quick tests/test_{nan_to_num,nan_to_num_backward,logaddexp,logaddexp2}.py
```

### Permutations, gathers and windows

* The dense and strided negative-view kernels have different pointer
  indexing. The original backward reapplies negation. The ordinary
  negation kernel flips the float sign bit. Enzyme reports missing
  adjoints for tt.bitcast and arith.xori. Multiply by negative one on
  NVIDIA floats, preserving the NaN quieting behavior checked by the
  bit-level tests. The integer and complex paths have separate semantics.
  The four pixel shuffle cases cover both files' generic permutations,
  the low-rank shuffle and the explicit unshuffle destination. The names
  of the two generic kernels coincide. Their source paths differ.
  All 85 pixel tests passed.
* Index selection uses both the dense and the compressed transpose
  routes. Repeated indices test accumulation. The table VJP for embedding
  is a dense gather pullback. Suppressing a padding row or dividing by
  frequency prescribes a different gradient for the same primal.
  The index and embedding suites gave 57 passes and three skips.
* The frozen im2col tuner launches a grid sized for 64 × 128 even when
  the winning tile differs. On a 54 × 187 result, filling the destination
  with NaNs and trying each original configuration left 0, 3,186, 3,186,
  4,114 and 6,642 unwritten elements. All written elements matched
  FP64 unfold. The fork derives grid and row count from the actual tile
  for every candidate. The comparison uses 27 × 30, covered by all
  candidates. Fold and unfold gave 46 passes and 56 skips.

```bash
python -m pytest -q --quick tests/test_{neg,neg_backward,neg_view_copy}.py
python -m pytest -q --quick tests/test_pixel_{shuffle,unshuffle}{,_backward}.py
python -m pytest -q --quick tests/test_{index_select,index_select_backward,embedding}.py
python -m pytest -q --quick tests/test_{im2col,im2col_backward,col2im}.py
```

### Elementary functions and bounds

* Asinh uses a common sign choice at the origin and a bounded
  logarithmic form. Sinc uses an even series below absolute phase
  0.25 to avoid a removable singularity and cancellation. With
  unrounded normal samples the frozen sinc VJP at −0.0010087001 is
  0.00479616 versus FP64 0.00485574. Its batch peak error 1.34e-5
  exceeds the FP32 limit. The benchmark uses a documented 1/64 grid
  with the exact origin. Reproduce this separate discrepancy and
  the im2col omissions with `python benchmarks/flaggems/reference_issues.py`.
* Evaluate SiLU with a nonpositive exponential argument. This avoids
  the nonfinite reverse intermediate at −100. Special entr uses
  native log on the positive real domain. The prescribed nonfinite
  derivatives at and below zero are outside this comparison.
* SiLU had 191 passes and 74 skips. The other three families had 653
  passes, one skip and 14 failures against native low-precision rounding
  (three asinh, eleven sinc). The asinh boundary cases have a separate
  FP64 test. The same-dtype regression checks remain in place. Treat
  the FP64-validated cases as first-order comparisons.
* Clamp uses ordered selections so the input receives endpoint ties.
  This includes equal and reversed intervals and NaNs. A single scalar
  bound selects a separate definition shared by clamp_min and clamp_max.
  Tensor bounds are a different contract. The clamp tests gave 650 passes
  and 40 skips.

```bash
python -m pytest -q --quick tests/test_{silu,asinh,sinc,special_entr}{,_backward}.py
python -m pytest -q --quick tests/test_{clamp,clamp_min,clamp_max}{,_backward}.py tests/test_clamp_nan.py
```

### Masked and online softmax

* The full, compact batch and compact source masks have three
  different primals. The saved-output pullbacks use the actual logits
  and probabilities. With a bool pointer the compiler says
  `saved-output-args requires known pointer accesses`. A passive
  contiguous uint8 view of the same bytes avoids the pointer bitcast.
  Combined reverse on the bool pointer is a working control.
  All 27 backward tests passed, including completely masked rows.
* Scaled softmax uses an independent original-size tuning search for
  reverse, zeroing the shadow between trials. Each trial recomputes
  the online reduction for its own partition. Static key length
  bounds scratch offsets. With two separate loads of the same logits
  VTC accumulates two rounded gradient contributions. A fixed 32-column
  trial on 50,688 BF16 values had 31 elementwise discrepancies.
  Widening the arithmetic alone left all 31. Reusing the loaded tiles
  for up to four blocks passed the same check. This reuses registers
  within the primal, with no user-managed tape. Longer rows retain
  the original two load loops and the rounding risk. A compiler
  opportunity is to coalesce adjoints before narrowing. Both new dtype
  tests and the two selected original tests passed.

```bash
python -m pytest -q --quick tests/test_masked_softmax_backward.py
python -m pytest -q --quick tests/test_scaled_softmax.py -k 'vtc or (128-64 and dtype0)'
```

### NaN-aware reductions

Nansum has six definitions. The single-axis, compressed, singleton
and direct global cases are one-to-one. The large reduction recomputes
the first stage so its partials are available to the final mask. Nanmean
has five definitions. The handwritten autograd node prepares a validity
tensor and count before backward. The generated version differentiates
the real mean from its input. The large mean replays partial counts
and sums, marks counts passive and propagates only the sum cotangent.
The runner verifies the launch order and times the entire backward.

The VTC APIs here take finite cotangents. Use nonempty valid sets for
nanmean and avoid indeterminate partial sums. At a NaN lane with an
infinite cotangent, ATen multiplies by zero and returns NaN. AD of
a selected constant returns zero. Those general APIs remain independent.
The runner explicitly selects nansum_vtc and nanmean_vtc for every
generated case. Neither switches to a handwritten kernel.

The reduction lengths are static to bound scratch. The unmodified
nanmean count is a cast of the predicate. Reverse mode attempts
to differentiate integer casts, addition and comparisons. Select
floating ones and zeros instead, using FP64 beyond 2²⁴ for exact
integer counts before converting to the original accumulation type.
A compiler fix could recognize the inactive predicate and count.
All 185 quick tests for nansum and nanmean passed.

```bash
python -m pytest -q --quick tests/test_nansum{,_backward}.py tests/test_nanmean.py
```

### Focused reproductions

Run one case at a time from the vtc-bench root. The failing probes
below deliberately propagate the original exception or mismatch.
All working controls also check a CPU FP64 value and pullback.

```bash
python benchmarks/flaggems/probes.py neg
python benchmarks/flaggems/probes.py div
python benchmarks/flaggems/probes.py bool_saved
python benchmarks/flaggems/probes.py bool_combined
python benchmarks/flaggems/probes.py byte_saved
python benchmarks/flaggems/probes.py scaled_runtime
python benchmarks/flaggems/probes.py scaled_static
python benchmarks/flaggems/probes.py nansum_runtime
python benchmarks/flaggems/probes.py nansum_static
python benchmarks/flaggems/probes.py nansum_inf
python benchmarks/flaggems/probes.py nanmean_cast
python benchmarks/flaggems/probes.py nanmean_selected
```

Neg and div exercise the unmodified sign bit and double-precision
division paths. Expect missing bitwise adjoints and an unsupported
`__nv_ddiv_rn`. The bool_saved, runtime-length and nanmean_cast cases
exercise the compiler errors above. The nansum_inf case checks the
nonfinite-seed policy. The other six are controls.

### Products and projections

* Batched matrix multiplication uses the original tuner in forward
  and the fixed backward tile policy for the pullback. Give masked
  contraction loads a defined zero and specialize the contraction
  extent. Fully divisible tiles have no mask or fill value. Both
  matrices are active. Baddbmm also differentiates a broadcast vector
  bias. Zero strides do the reduction directly in FP32. BF16 ATen and
  the handwritten kernel round each scaled contribution before summing.
  Unbroadcast the expanded gradient in autograd after rounding for
  FP16 and BF16. Timing includes that work. Both suites together
  gave 333 passes and 144 skips, including the cancellation, nonfinite
  scale, activity, hook and stream tests.
* The outer product cases replace two vector reductions with one
  generated VJP. Real ger uses the original shape and swizzle mapping.
  Complex ger operates on interleaved real fields throughout AD.
  The reference uses complex128 arithmetic on the FP64 views of
  both vectors and the nonscalar complex cotangent. The dense outer
  path has a different flat grid and originally used two mv calls.
  Ger and outer gave 49 passes.
* The public generic mm_backward wrapper requires Hopper. For the
  small tested sizes its provider is a portable Triton kernel in
  runtime/backend/_nvidia/hopper/ops/mm.py. Call that provider
  directly on the RTX 5090 without changing the device identity.
  Both workers use the same generic forward. The general matrix
  entry compares two independent gradients. The symmetric product
  takes one matrix and a nonsymmetric seed. On the reference side
  PyTorch accumulates the two contributions through the transpose
  view. Use only the complete backward timing for that case.
* Linear covers the matrix product, the direct short-row GEMV,
  the split-K partial reduction, and the weight transpose above
  the original packing threshold. There are three handwritten
  launches in order, two matrix products and a bias reduction.
  Static K and chunk extents bound loop scratch. The split-K final
  kernel is affine, so the pullback uses zero partials. For the
  transpose case, replay actual weight packing and reverse the
  packed matrix kernel followed by the transpose. In all cases
  the bias point can be zero because it is affine and absent from
  the backward API. The existing linear_backward tests gave
  64 passes and two skips. The four additional tests checked all
  three outputs together and each in isolation.
* A clean 97-case checkpoint completed all 194 FP32 worker checks.
  Its FP16 run exposed additional cast launches in both reference
  RMSNorm cases and 3D replication padding. Verify the exact extra
  Triton casts at reduced precision. All three cases passed
  in both workers with both FP16 and BF16 after this accounting fix.

```bash
python -m pytest -q --quick tests/test_{bmm,baddbmm}{,_backward}.py
python -m pytest -q --quick tests/test_{ger,outer,mm,linear,linear_backward}.py
```

### Ranking, class scores and negative log likelihood

* At the margin hinge the reference tests for strict positivity,
  and it always returns a zero label gradient. With scores [1, −1, 1.5]
  against zero, positive labels, unit margin and seed [3, 4, 2],
  FlagGems gives [0, −4, 0] on the first input and all zeros on the
  target. PyTorch gives [−3, −4, 0] and [−3, 4, 0]. Reproduce with
  reference_issues.py. Select the unclipped value at equality and
  express BF16 rounding with floating conversions. Keep the two
  reductions separate so their own VTC nodes handle scaling.
  All 11 ranking checks passed. The comparison uses a passive label
  and a quarter grid with an odd eighth margin to avoid ties.
* Cross entropy differentiates logits with passive labels and weights.
  Preserve the class and spatial tile search, specialize class count
  and reset the logit shadow before each trial. The frozen index
  primal reads the target logit under a spatial mask before multiplying
  by the ignore mask. An out-of-range negative ignore index may thus
  cause an out-of-bounds read. In the comparison ignore class 2.
  The fork masks the load itself and tests −100. For reductions,
  differentiate sum_and_scale at zero scores with the passive
  denominator. A pointer mode consumes the existing saved total
  directly, avoiding the original device-to-host scalar read.
  The benchmark includes the probability-target mean and all three
  unreduced specializations. All 15 quick checks passed.
* For the two primitive NLL forwards and N-D NLL, compare direct
  unreduced stores. The original NLL backward dispatcher uses
  ops/nllloss.py's _gradient, despite two similarly named dormant
  kernels. The generated direct VJPs have their own entry points.
  Some reduced variants elect a final program with an atomic counter
  and read other programs' partials. Reversing that synchronization
  is a separate problem. In the dedicated NLL2D operator, both stages
  are explicit. The mean replays the first kernel to recover weight
  partials, then runs two VTC kernels. The sum needs no replay.
  The full NLL quick suites gave 248 passes.

```bash
python -m pytest -q --quick tests/test_{margin_ranking_loss,cross_entropy_loss}.py
python -m pytest -q --quick tests/test_nll_loss*.py
```

### Vector products and multiplication

* All eight dispatched layouts of linalg_cross use VTC on the generic
  path. The ninth kernel is the original scalar-load complex variant,
  exercised directly. Real backwards can fuse both operands. The
  handwritten complex path launches two conjugated cross products.
  Broadcast additionally needs a sum on the frozen side. Check the
  launch sequence, including repeated names, and both real components
  of complex128 PyTorch gradients. The packed kernel's `tl.split` fails
  with `could not compute the adjoint ... tt.split`. This looks like
  missing AD functionality. The replacement gathers individual columns
  from the same packed loads. Both probes below use five triples.
* A cross-product broadcast over 16,384 entries produced a maximum
  absolute error of 0.0010986 with generated FP32 atomic accumulation.
  This exceeded the upstream tolerance. At a fan-in of at least 1,024,
  the caller widens the accumulation, then casts back. Investigate
  blocked reductions in the compiler to avoid long atomic chains. The
  two quick suites passed all 102 cases after this change.
* Multiplication covers the seven generic definitions and five
  additional portable Triton kernels in the NVIDIA Hopper module. These
  tests import that module explicitly. The `_Heads` tests call the
  actual autograd node, bypassing the device and Triton-version gate on
  its public dispatcher. These are CUDA results on a 5090, with no
  claim about native Hopper dispatch. For the two scalar variants,
  compare with the frozen fused tensor VJP with a passive scalar tensor.
  The source has no separate scalar VJP. Both runtime-stride cases
  pass packed metadata as a passive input prepared outside the timed step.
* On this Triton build, plain Python tuple metadata in the original
  `_mul_backward_kernel` gives `AttributeError: 'tuple' object has no
  attribute 'value'` in `_mul_backward_linear_offset` or
  `_mul_backward_grad_one`. The host adapter in [products.py](products.py)
  explicitly wraps the tuples in `tl.constexpr` at launch. It invokes
  the unmodified frozen JIT bodies. This is a caller compatibility issue.
* In complex multiplication the two output pointers address disjoint
  components of the same interleaved array. `from_seed` makes its argument
  contiguous, so applying it separately to those views contradicts their
  stride-two addressing. Clone the whole complex seed once and bind the
  two strided views explicitly. The plane-major head kernel similarly
  needs the cotangent in physical H,M,D order. The runner checks
  pre/post byte fingerprints in addition to numerical agreement.
* Low-precision broadcasting in multiplication needs a rounded product
  before summing back to the operand shape to match PyTorch. With the
  default one-step FP32 accumulation, two BF16 upstream checks could
  fail near cancellation. The fork materializes the expansion for those
  cases and reduces the generated rounded contributions. Report the
  complete backward. The ordinary FP32 cases keep a single VTC launch.
  All seven generic cases passed FP64 and all five real generic cases
  also passed with FP16 and BF16. All 56 non-quick derivative tests and
  16 Hopper-specific activity tests passed. The profiler assertion checks
  both input initializations and a single generated compute kernel.

From the benchmark checkout, the first probe is expected to fail.

```bash
python benchmarks/flaggems/probes.py cross_split
python benchmarks/flaggems/probes.py cross_gather
python run-benchmark.py flaggems --op cross_complex_broadcast --op mul_complex_runtime --check-only
(cd flaggems-ref && PYTHONPATH=src python -m pytest -q --quick tests/test_mul.py -k backward_basic)
(cd flaggems-vtc && PYTHONPATH=src python -m pytest -q --quick tests/test_linalg_cross{,_backward}.py)
(cd flaggems-vtc && PYTHONPATH=src python -m pytest -q tests/test_mul{,_hopper_vtc}.py -k 'backward or vtc')
```

Earlier matrix test follow-up on this environment gave 333 passes
and 144 skips for batched multiplication, and 142 passes and 116 skips
for mm and linear. The seven-replay smoke test for mm_syrk and
linear_split produced whole-backward durations and ratios for both
cases. The runner suppresses single-kernel ratios for the former
because the transpose view needs a separate accumulation.

### Cartesian products, permutations and logsumexp

The eight-pointer Cartesian kernel has independent activities and passive
padding pointers. The generic kernel originally addresses its operands
through constexpr integer addresses. A pointer constant cannot carry a
shadow. Pack the vectors temporarily with FlagGems cat, use constant
starting offsets in the same gather, and return views of the packed
shadow only for requested operands. Neither forward retains the vector
values. The original backward specializes on the addresses of freshly
allocated outputs. Collect register and spill counts after the kernel's
first launch, when Triton has loaded the CUDA handle. Flip uses the
original generated copy at its real rank. Both its point and its shadow
are shifted to the origin of the negative-stride view.

* All 47 flip quick tests passed. Non-quick Cartesian and multiplication
  checks gave 175 passes together. Two extra low-precision tests verify
  the FlagGems post-reduction. The runner checks its exact kernel sequence
  in addition to the VTC kernel, and records it in `postprocess`.
* The generic and special logsumexp modules define different kernels
  with matching names. The source ledger distinguishes them. Both use
  the forward heuristics and saved output with a static reduction extent.
  The special namespace has no handwritten backward of its own, so pair
  it with the common logsumexp backward. The two-axis generic comparison
  includes one replay followed by both generated pullbacks. The hand
  kernel does its own multi-axis addressing in one pass. The VTC path
  recomputes earlier axes, without extra tensors in the forward state.
  The two quick suites gave 38 passes. All 130 selected non-quick
  backward and VTC tests in test_logsumexp.py passed.
* Numerical behavior matters for the API. Initially substituting the
  generated backward into the original autograd node failed both
  keepdim settings of the upstream large-magnitude BF16 test. The test
  explicitly requires the expression using the rounded saved output.
  Keep this contract on the original API. The generated entry
  `logsumexp_vtc` always differentiates the stable primal and uses
  the same saved state. The special entry is
  `special_logsumexp_primal_vjp`. Neither dispatches to a manual VJP.

For the upstream seed 2468 and a 32 by 17 tensor scaled by 30,
the rounded expression has significantly higher error than the
generated derivative. The following relative L2 values compare with
CPU FP64 autograd only on finite rows. The all-negative-infinity row
was checked separately for all NaNs on both sides.

| dtype | frozen | generated |
| --- | ---: | ---: |
| FP32 | 1.29e-6 | 5.09e-8 |
| FP16 | 7.04e-3 | 1.74e-4 |
| BF16 | 2.80e-2 | 1.48e-3 |

These measurements concern a rounding-sensitive case. They do not
change the normal benchmark thresholds. A rewrite to exploit the
stored result should preserve this distinction at low precision.

```bash
python benchmarks/flaggems/probes.py lse_ref
python benchmarks/flaggems/probes.py lse_vtc
python run-benchmark.py flaggems --op logsumexp --op logsumexp_multi --check-only
python run-benchmark.py flaggems --op cartesian_prod_generic --op flip --replays 7
(cd flaggems-vtc && PYTHONPATH=src python -m pytest -q tests/test_logsumexp.py -k 'backward or vtc')
(cd flaggems-vtc && PYTHONPATH=src python -m pytest -q tests/test_cartesian_prod.py tests/test_mul.py -k 'cartesian_prod or backward or vtc')
```

### Norms and reduction contracts

The vector path retains FlagGems' row tuner or full two-stage reduction
and the original compressed input and norm. `vector_norm_vtc` applies a
generated VJP. Full reductions locally recompute their partials. The
strided `norm_primal_vjp` handles the independent tensor reduction and
`linalg_norm_one_vjp` covers the separate linalg unit-order kernel.
The two-stage norm plan uses the square root for order 2 and strong
zero propagation at the origin. Order 1 evaluates the identity power
explicitly. Other general powers still encounter the external pow call.
The new entries reject unsupported orders. The original APIs retain
their existing configurations.

The quick vector norm suite passed 324 tests. The eight vector cases
also passed both checkouts at FP32 (tail and dense) and BF16 (tail).
Five norm and linalg cases cover full, strided, unit and tied reductions.
Infinite launch constants are recorded as strings to keep strict JSON.

| Independent probe | Observed on dev32 | Implication |
| --- | --- | --- |
| `max_runtime` vs `max_static` | The runtime loop reports a memref.alloc scratch offset overflow. A static bound passes. | Reverse scratch planning. Specialize the loop bound in the affected primals. |
| `abs_zero` vs `abs_guard` | All 32 gradients at zero disagree with the zero subgradient. Explicitly selecting zero there passes. | Caller choice of subgradient. Applied to absolute norms. |
| `nested_ties` vs `flat_ties` | Three maxima at 0, 1 and 31 receive fractions 1/4, 1/4, 1/2 from nested maxima. The flat maximum gives 1/3 each. | Each local rule is consistent. Equal global ties require one reverse tile, currently limited to 65,536 values for extrema. A tie-count-aware reduction could extend this. |
| `split` vs `gather` | Missing adjoint for tt.split. Two gathers pass. | Missing AD support for packed loads. |
| `product`, `product_zero`, `product_zeros`, `scan`, `product_scan` | All agree with FP64, including one and two zero factors. | Use native reductions and scans before considering primal changes. |

Run a failing probe individually to expose the exception or disagreement.

```bash
python benchmarks/flaggems/reduction_probes.py nested_ties
python benchmarks/flaggems/reduction_probes.py flat_ties
python run-benchmark.py flaggems --op vector_l2_full --op vector_max --op norm_strided --op linalg_norm --check-only
(cd flaggems-vtc && PYTHONPATH=src python -m pytest -q --quick tests/test_linalg_vector_norm_backward.py)
```

The separate norm, norm_backward and linalg_norm quick suites passed
248 tests with 13 skips. Six SVD reference cases initially failed
before dispatch because cuSolver could not resolve
`cublasSetEnvironmentMode`. The following process-local selection of
matching CUDA 12.9 libraries resolved those failures.

```bash
(cd flaggems-vtc && LD_PRELOAD=/usr/local/cuda-12.9/lib64/libcublasLt.so.12:/usr/local/cuda-12.9/lib64/libcublas.so.12 PYTHONPATH=src python -m pytest -q --quick tests/test_{norm,norm_backward,linalg_norm}.py)
```

### Products and cumulative scans

* All seven product reduction bodies are covered. The raw inner and
  non-inner kernels retain the forward heuristic. The standalone row kernel
  retains the original tuner. All three use static reduction extents to
  bound reverse scratch. For these raw paths and the two-stage
  `prod_full`, the manual comparator requires the training forward's zero
  counts. The runner prepares them on the frozen side before timing and
  checks both preparation launches. The VTC side has no such saved tensor.
* `prod_training` and `prod_training_full` cover the actual training
  primal. The VJP recomputes partials and treats integer counts and the
  extra product store as passive. FP32 tail and dense and BF16 tail passed
  on both checkouts for all six product cases. The upstream quick product
  suites passed 96 tests and skipped three.
* The initial full training input with 3,409 near-unit factors misses
  the FP32 bound in **both forwards**. The frozen product is 0.94472355,
  relative error 3.2582e-6 to FP64. The raw version gives 0.94472498,
  relative error 1.7440e-6. Different multiplication trees are a likely
  numerical cause. Reproduce this separately below. The checked full
  training case uses 949 or 1,024 factors. The row training case still
  covers 2,081 and 4,096 factors with zero counts. Thresholds are unchanged.
* Five sum scans and three product scans exercise a single partition.
  Row, flat and interior-axis kernels are distinct. The direct strided
  sum uses NVIDIA's FP64 accumulator on FP32 inputs. The column-major
  specialization is invoked explicitly. Product totals are passive when
  no carry is required. Both FP32 configurations passed, as did the four
  applicable FP16 sum scans. Quick scan suites passed 98 tests with 178
  skips. Separate new zero-factor tests also passed. The FP16/BF16
  cumprod backward uses a data-dependent host check followed by a possible
  PyTorch replay, outside this one-kernel comparison. The strided low
  precision sum uses a bit-level rounding correction.
* `logcumsumexp_kernel` fails in the original kernel and independent
  probes. Only single-input addf and mulf scans are supported. The
  logaddexp combiner needs external exp and log1p reverse rules as well.
  Preserve stable small terms when addressing this limitation.

```bash
python benchmarks/flaggems/reference_issues.py
python benchmarks/flaggems/scan_probes.py original
python benchmarks/flaggems/scan_probes.py scan
python benchmarks/flaggems/scan_probes.py exp
python benchmarks/flaggems/scan_probes.py log1p
python run-benchmark.py flaggems --op prod_full --op prod_training --op cumsum_axis --op cumprod_rows --config dense --check-only
(cd flaggems-vtc && PYTHONPATH=src python -m pytest -q --quick tests/test_{prod,prod_backward,cumprod,cumsum,cumsum_backward}.py)
```

### Hadamard transforms

The seven standard kernels use the same source for the forward and the
handwritten symmetric transform in backward. A common launch helper keeps
the original selection by width, rows and dtype. The new
`hadamard_transform_vtc` entry calls the same primal. On dev32, autodiff used an
equivalent XOR gather because split and join lacked reverse rules.
Both independent probes pass on dev42. The fork now uses the original
split and join in all seven kernels, eliminating the dense gather
adjoint. No tape is needed. The padded case uses the same
zero extension and result slice in the generated path.

Both benchmark shapes passed against dense FP64 Sylvester matrices at
the native dispatch dtypes. The original 35 quick tests passed. Three
additional pullbacks cover padded BF16, native BF16 and width 2,048. The mixed-radix 3, 5 and 7 kernels are separate
raw forward APIs. They do not pass through the standard custom autograd
function. Their original inventory label overstated backward coverage.

```bash
python benchmarks/flaggems/reduction_probes.py split
python benchmarks/flaggems/butterfly_probe.py join
python benchmarks/flaggems/butterfly_probe.py gather
python run-benchmark.py flaggems --op hadamard_1d --op hadamard_256_4row_native --check-only
(cd flaggems-vtc && PYTHONPATH=src python -m pytest -q --quick tests/test_hadamard_transform.py)
```

### Variance, standard deviation and joint moments

* `var` and `var_full` compare against the existing var_mean backward
  with a zero cotangent for the unused mean. Joint `var_mean` receives
  two independent cotangents. Row reverses specialize only the loop
  bound. Global reverses replay partials locally. A library-independent
  Welford example fails with “reverse mode supports single-input
  addf/mulf/maxnumf/minnumf reductions”. The generated merge uses sums of
  weighted means and centered second moments. The original forward still
  uses its tuple reduction.
* The initial full var_mean VJP differentiated the common reference
  sample literally. At 32 × 1,024 with seed 42, the peak normalized
  error reached 2.29e-5 at element zero. All other elements were within
  1.2e-7. Summing cancelling terms in input precision also penalized
  FP16 and BF16. For the VJP only, replay about a fixed zero origin in
  FP64. This also keeps the squared residual representable for finite
  FP32 inputs. Both benchmark shapes passed and the fork has a separate
  regression for the common sample across three dtypes. A compiler
  rewrite for shifted moments should address the cancellation before
  reducing precision.
* The training std forward produces mean and standard deviation via
  std_mean. The four raw std comparisons use the distinct inference
  kernels, preparing the manual VJP's saved mean outside timing.
  Preserve the original tuner and use its existing scalar merge
  specialization for reverse. Constant inputs exercise strong zero.
* Joint standard deviation and mean has real and complex row, interior,
  strided and global paths. Treat complex values as interleaved real
  components and compare against CPU complex128. VTC reuses the two
  original saved outputs. Full reductions locally replay the original
  scratch layout. Interior and full complex paths also needed the fixed
  origin in wide arithmetic. The FP32 Welford map uses a scalar merge
  in reverse. Missing output seeds, repeated calls and joint seeds are
  tested in the fork. Zero or negative degrees of freedom have separate
  ATen semantics and are excluded by the generated entry points.
* At 128 × 1,024 the unscaled FP16 joint input gradient lies entirely
  below the normal range. Even rounding the FP64 answer once gives a
  relative L2 error of 0.002348. The frozen and generated errors were
  0.002359 and 0.003223. Scaling both seeds by 32 on both sides lowers
  the floor to 0.000209. The runner records this choice for this single
  configuration. All tolerances are unchanged.
* The two FP32 variance shapes, FP16 tail and BF16 tail passed. The raw
  std cases passed both FP32 shapes and FP16 tail. All nine joint cases
  passed both configurations. The final var_mean and backward quick suites
  passed 194 tests. The standalone var tests passed in the earlier combined
  198-test run. Raw std suites passed 198 with 12 skips. Joint std_mean
  suites passed 406 with 36 skips.

```bash
python benchmarks/flaggems/welford_probe.py
python benchmarks/flaggems/reference_issues.py
python run-benchmark.py flaggems --op var_mean_full --op std_full --op std_mean_non_inner_complex --op std_mean_full_half --config dense --check-only
(cd flaggems-vtc && PYTHONPATH=src python -m pytest -q --quick tests/test_{var,var_mean,var_mean_backward,std,std_backward,std_mean,std_mean_correction}.py)
```

### Layer, residual, group and instance normalization

The three layer kernels, two fused residual kernels, two group kernels
and four instance kernels have 22 checked configurations. All passed both
FP32 shapes. Tests exercise passive, missing, input-only and joint affine
parameters where supported. Compare the single generated launch with
either a small backward or the full manual sequence. In particular the
large group cases have four manual stages. Residual addition in the
manual path returns the seed directly.

* Preserve the original forward choices, including the selected tiles.
  Specialize loop extents where needed for bounded AD scratch. Reuse
  actual mean and inverse standard deviation when available and the
  specialization matches. On a wider accumulation path, generate combined
  reverse and write any passive outputs into fresh scratch. The VJP of
  additive bias and residual arguments is independent of their original
  value. Use zeros at replay when the forward did not retain them.
  Never differentiate or replay the instance running-state update.
* Generic group normalization originally masks channels against the
  whole tensor, so padded lanes can read the next group. On arange(30)
  viewed as (1, 6, 5), two groups give means [12.667, 22] in the snapshot
  and [7, 22] in FP64. Maximum output error is 1.445. The fork also
  bounds the lane within the group. Both sides use power-of-two group
  widths for comparisons. The regression includes six and eight channels.
* The independent rsqrt probe isolates the missing external
  `__nv_rsqrtf` rule. The native Triton rsqrt and reciprocal of sqrt
  pass. The group primal uses the native operation. Consider lowering
  the external call before AD where the numerical contract allows.
* **The instance_eval comparator is the frozen fixed-statistics batch
  VJP.** The original instance backward always applies training terms.
  For seed 802, (2, 3, 11) in evaluation, dX relative L2 is 0.5912.
  Parameter gradients agree. The library's fixed-statistics batch kernel
  computes the same evaluation map and has dX relative error 3.59e-8.
  The evaluated forward and VTC primal are the instance kernel on both
  sides. The reproducer checks the error and the alternative independently.
* A separate random two-element training test failed once in the legacy
  backward. A fixed input reproduces an absolute dX error of 0.000387
  against FP64 at the upstream 0.0002 absolute tolerance. Keep this
  cancellation case separate from the evaluation issue. The frozen
  quick suite passed 9 on a new random draw. The fork rerun including
  TE passed 29 with 6 skips. The layer, group and fused residual suites
  passed 179, 106 and 53 respectively, with 361 layer skips.

```bash
python benchmarks/flaggems/reference_issues.py
python benchmarks/flaggems/rsqrt_probe.py libdevice
python benchmarks/flaggems/rsqrt_probe.py triton
python run-benchmark.py flaggems --op layer_loop --op group_norm_large --op post_layer_norm --op instance_eval --check-only
(cd flaggems-vtc && PYTHONPATH=src python -m pytest -q --quick tests/test_{layer_norm_backward,group_norm,post_layer_norm_residual,instance_norm}.py)
```

### Batch normalization and Transformer Engine RMSNorm

* The TE forward already returns reciprocal RMS. Its backward ABI omits
  epsilon. Keep that function intact and pass the actual forward scalar
  to the separate generated entry. Test centering and preallocated output.
  The large kernel specializes the loop extent, keeping the original tile.
  The tall case includes both launches of the manual scale reduction.
* Training and evaluation use different batch normalization statistics.
  Mark the returned estimates passive. Keep the original training
  update in forward only and check the buffers after every pullback.
  For training in the runner, initialize fresh state from identical
  inputs and compare updated mean and variance as two more outputs.
  The frozen functional spelling that mutates state receives private
  copies on both sides. The generated API never aliases missing writable
  estimates to the input. Small channels, chunked planes and input-only,
  affine-only and missing parameters have separate checks.
* Preserve the original tuners and their chosen tiles. Channels with
  dynamic iteration counts use static extents for bounded scratch. Where
  the reciprocal square root of active variance calls libdevice, use
  native Triton arithmetic. For the functional update, mean and inverse
  scale are views of one allocation. VTC requires disjoint storage for
  saved outputs. Use combined reverse with temporary passive destinations.
  The split variant replays only the partial statistics. Both VJPs
  contribute to the same input shadow, which starts at zero only once.
* The generic cuDNN-compatible case has distinct FP64 inference and
  three-stage training primals. The NVIDIA module uses the generic
  training forward with its own FP64 backward. The two FP64 training
  cases verify this dispatch. FP16 uses FP32 parameters. The names
  describe the FlagGems API, with Triton code on both sides.
* Centering on the first sample produced cancelling contributions at
  that input. The three-stage case at (3, 5, 7, 113) with seed 869
  missed the peak test (6.70e-5 absolute error at peak 5.64). Replay
  partial, merge and apply in their existing double specialization.
  The NVIDIA channel loop reached 7.34e-5 normalized peak error on
  dense seed 42. Its split version reached 1.55e-5. These kernels now
  take an optional origin. The original forward uses the first sample.
  Reverse uses the existing saved mean as a fixed center for the
  mathematically shift-invariant normalization. No new tape is retained.
  Recognizing this invariance in the compiler could avoid the cancellation
  and the need to widen these reductions.
* For the generic three-stage primal, seed 42 at (3, 5, 7, 113) with
  zero-centered random inputs gives saved-mean relative L2 7.29e-6 on
  both sides. Maximum absolute error is 1.08e-7. The normalized result
  and inverse scale pass. The training profiles for this family use a
  population mean of 0.5, with the zero-centered diagnostic retained
  in reference_issues.py. This changes neither tolerances nor gradients.
* The benchmark cases above passed the two standard shapes and the
  supported FP16 tail profiles. Tests included 254 upstream batch
  normalization passes, 36 activity and layout passes, 14 functional
  passes with two skips, and 225 cuDNN-compatible passes with nine
  skips. The earlier clean checkout of 222 definitions also passed all
  217 default comparisons. A separate dense check found the signed
  3,072-element dot on the frozen forward off by 3.16e-6 relative
  (condition number 905). Both gradients pass. Keep this partial-tile
  diagnosis in reference_issues.py. The dense one-block case now uses
  2,048 elements to fill a complete tile.

```bash
python benchmarks/flaggems/reference_issues.py
python run-benchmark.py flaggems --op batch_update_split --op cudnn_bn_nvidia_loop --op te_rmsnorm_tall --config dense --check-only
python run-benchmark.py flaggems --op cudnn_bn_eval_double --op cudnn_bn_train_double --op cudnn_bn_large_double --dtype fp64 --check-only
(cd flaggems-vtc && PYTHONPATH=src python -m pytest -q --quick tests/test_{te_rmsnorm,batch_norm_no_update,batch_norm_no_update_backward,_native_batch_norm_legit_no_training,batch_norm,batch_norm_impl_index,batch_norm_impl_index_backward,native_batch_norm_legit_functional,batch_norm_with_update,native_batch_norm_backward,native_batch_norm_backward_masks,vtc_batch_norm,batch_norm_with_update_functional,cudnn_batch_norm,cudnn_batch_norm_backward}.py)
```

## Statistics, diagonal and copy kernels

* The elemental batch-normalization VJP accepts all five activities.
  For the benchmark the supplied statistics are fixed. Compare to the
  evaluation backward with saved mean and inverse scale. In training,
  compose the separate statistics and element functions through autograd.
  The single-channel and multi-channel statistical reductions each have
  two differentiable outputs and a bounded grid-stride loop. Keep their
  chosen autotune parameters and include the external sum of the two
  paths to the input gradient in the backward timing.
* `diag_vector` and `diag_matrix` use the reciprocal FlagGems kernels
  as manual transpose maps on square output and input matrices. The
  generated matrix VJP also handles rectangular inputs. `diagonal_copy`
  reads from a strided view, while large `diag_embed` writes through one.
  The VJPs use views of the original base geometry. A contiguous seed
  in place of the strided diagonal would read the wrong cells.
* The final `diagflat` tile in the reference clamps its starting point,
  repeating identical stores in the overlap. Add an ownership mask so
  the cotangent is consumed exactly once. The combined fill and scatter
  path uses distinct passive integer fill storage during replay.
  The separate zero-fill path only needs a reverse of the scatter.
  Check both interleaved components in the complex case.
* `diagonal_scatter` starts with a private copy of its first argument.
  Reverse of an ordinary store consumes the overwritten lanes of a
  private seed. Its residual is the gradient of the initial buffer.
  One generated launch produces both gradients. The manual reference
  uses two. `reshape_as` exercises a tiled copy of a transposed source.
  `to_copy` exercises a same-device widening cast.
* Tests passed for the normalization components (80 passed, two
  skipped), diagonal operations (1,401 passed, 260 skipped), diagflat
  (143), diagonal scatter (60), reshape (23) and casts (45). Both FP32
  shapes and the real FP16 tail cases passed. A six-case timing smoke
  also verified the extra `backward_gpu` scope for both embedding paths.
  The frozen diagonal gather constructs three host-side metadata tensors,
  so these two cases use eager GPU event sums on both sides.

```bash
python run-benchmark.py flaggems --op diag_embed --op diag_embed_view --op diagonal_copy --op diagonal_scatter --op diagflat_tile --op batch_stats --replays 7
python run-benchmark.py flaggems --op batch_elemt --op batch_stats_multi --op reshape_as --op to_copy --op diagflat_scatter --op diagflat_fill --dtype fp16 --check-only
(cd flaggems-vtc && PYTHONPATH=src python -m pytest -q --quick tests/test_{batch_norm_stats,batch_norm_elemt,batch_norm_backward_reduce,batch_norm_backward_elemt,diag,diag_embed,diag_embed_backward,diagonal_copy,diagonal_scatter_backward,diagflat,reshape_as,to_copy}.py)
```

## Indexed assignment and unpooling

* `select_scatter` and `slice_scatter` have single-primal dense cases.
  On strided or expanded inputs, reverse each of the actual copy and
  assignment launches in order. Use the original storage offset when
  binding the private shadow and independent logical positions for
  expanded tensors. Full backward accounting includes view gradients.
  The irregular slice base uses size (2, 3, N) and strides (3, 2, 8).
* The 2D and 3D unpooling pullbacks use the saved index tensor, a zero
  point and the forward tuner's selected launch. The two 3D cases have
  different manual gathers. Indices come from disjoint pooling windows.
  A conflicting-index forward has no deterministic output to compare.
* `as_strided_scatter` compares **source activity only**. With a base
  of eight entries, a length-three write at stride two and offset one
  and seed [1, 2, 3, 4, 5, 6, 7, 8], native PyTorch and the frozen
  backward both give base gradient [0, 2, 0, 4, 0, 6, 0, 0]. The
  clone-and-assign definition, finite differences and generated VJP
  instead keep [1, 0, 3, 0, 5, 0, 7, 8]. The source gradients agree.
  The full-coverage case differentiates a plain copy. Partial writes
  replay the passive owner kernel without keeping its storage-sized
  result. Their metadata allocation requires eager GPU timing. The
  fork tests check both gradients against differentiable assignment.
* The strided backward helpers in `as_strided_scatter` and `put` access
  tuple metadata with `.value`. A raw tuple on the pinned Triton raises
  AttributeError. Pass those arguments as explicit constexpr on the
  fork. For the frozen comparator this host wrapping is needed only for
  as_strided_scatter, using the same adapter as mul in compat.py.
* `put_source` differentiates the scatter only. `put` and `put_complex`
  include the initial copy. Use unique indices in overwrite mode. Use
  repeated indices with atomic accumulation in `put_add`. `put_bfloat`
  includes both copies, the FP32 scatter, the narrowing kernel and
  autograd of the existing promotion casts. Test negative indexing and
  non-contiguous seeds and verify no seed or input is modified.
* With `--quick`, the select and slice suites passed 200 tests with
  one skip, unpooling 80 with seven skips and strided scatter all 24.
  Put passed 215, excluding 24 out-of-range device trap subprocesses.
  Both FP32 shapes and supported FP16 tail cases passed, as did the BF16
  staged variant at both sizes. A six-case timing check also passed.

```bash
python benchmarks/flaggems/reference_issues.py
python run-benchmark.py flaggems --op put_source --op put_add --op put_complex --op select_scatter --op slice_scatter --config dense --check-only
python run-benchmark.py flaggems --op as_strided_scatter --op put --op put_bfloat --op max_unpool3d --op select_storage --op slice_storage --replays 7
(cd flaggems-vtc && PYTHONPATH=src python -m pytest -q --quick tests/test_{select_scatter,select_scatter_backward,slice_scatter,slice_scatter_backward,max_unpool2d,max_unpool3d,as_strided_scatter,put}.py -k 'not index_out_of_range')
```

## Masked compaction, assignment and fill

* Single-program select differentiates a masked store at the prefix
  offsets. For larger inputs, recompute the original integer mask counts
  and cross-program prefix. The row writer originally had a dynamic loop
  and failed with `cannot prove a constant upper bound for Triton tape length`.
  Bound the loop by the existing blocks-per-row count, guard the short
  final row and retain the peeled last block. With several blocks per
  row the output pointer survives into reverse, so pass an explicit
  temporary destination and private seed. No user tape is retained.
  The frozen VJP calls `.item()` to check the number of selected elements.
  Compare eager GPU event sums and include any count transfer.
* Sparse masked scatter differentiates the assignment alone when only
  the source is active. When both inputs are active, reverse the
  pointwise copy using the remaining seed. In the dense path both
  gradients come from a single generated projection. Replay the count
  and scan for a multi-tile mask. The manual input VJP uses masked fill
  with zero. Its source VJP counts and compacts into a zeroed buffer.
* Masked fill has four source definitions for real or complex input and
  host or device scalar. Compare input activity to the existing zero-fill
  transpose. The real device-value case also tests the value gradient
  in the fork. Interleaved complex outputs need explicit `Duplicated`
  bindings since VTC's no-need mode requires disjoint output storage.
* Both FP32 shapes and all real FP16 tails passed. Tests had 44 passes
  for select, 58 passes and 28 skips for scatter, and 91 passes and 14
  skips for fill. The timing smoke covered single and multi-program
  selection and both sparse scatter activity choices.

### Sinc precision follow-up

The separate low-precision sweep found FP16 tail relative L2 0.0021213
and normalized peak 0.0070757 on the frozen sinc gradient. BF16 had
0.01329 and 0.039845. Both dense cases also exceed the limits. The
frozen code explicitly rounds the phase, products and trigonometric
functions at every step before subtracting. The generated path with
FP32 promotion passes all four low-precision checks. It launches two
widening copies and a narrowing copy around the VJP. This is a potential
cast fusion opportunity. Keep only FP32 for paired timings. The
diagnostic reports both sides including the failing reference without
changing inputs or error thresholds.

```bash
python benchmarks/flaggems/precision_issues.py
python run-benchmark.py flaggems --op masked_select --op masked_select_scan --op masked_scatter_sparse --op masked_scatter_pair --replays 7
python run-benchmark.py flaggems --op masked_fill_tensor --op masked_fill_complex_tensor --op masked_scatter_rows --config dense --check-only
(cd flaggems-vtc && PYTHONPATH=src python -m pytest -q --quick tests/test_masked_{select,select_backward,scatter,scatter_backward,fill}.py)
```

## Index updates and generated entries

* The [emitted entries](emitted.csv) link a verified runtime kernel
  name to its generator in templates.csv. Coverage includes one additional
  row per verified template, beyond the 23,263 static JIT and Gluon
  definitions. Generating more ranks does not create new entries.
* Out-of-place `index_add` uses the rank-specific JIT function emitted by
  `generate_index_add_kernel`. Its original Python wrapper now exposes
  the materialized entry. `index_add_` has independent dense, unique-index
  and BF16 staging launches. The runner mutates a private destination.
  Replay the uniqueness check with the original passive map, with no
  extra saved tensor. That route uses eager GPU timing because the check
  reads a status scalar. BF16 includes both cast VJPs. Unit alpha compares
  the gather directly. Fork tests also cover a negative scale.
* The contiguous and strided index fill kernels and the dense copy now
  take the number of grid-stride iterations as a constexpr argument.
  They keep the launch cap and last-block masks. The strided case uses
  a matching noncontiguous cotangent. The two tail kernels only handle
  int64 on backends without native int64 support.
* For `index_fill_value`, a BF16 scatter with shape (11, 17, 67) and
  seed 42 produced 26.375 versus the FP64 result rounded to 25.75.
  Widening only the bound scalar still lost 2.4% because the broadcast
  store's reverse reduction operated at destination precision. Replay
  the linear operation with FP32 destination and seed when a low-precision
  scalar is active. BF16 relative error is now 0.000261. A compiler
  opportunity is to accumulate the broadcast cotangent in FP32 without
  promoting the whole destination. The exact-rounding tests cover both
  layouts. The manual tensor-value wrapper also computes the base
  projection for value-only activity. Its gather uses a native sum.
* Tests had 74 passes for index fill and 250 passes with 18 skips for
  index addition. Both default shapes and FP16 and BF16 variants passed.
  The five-case timing smoke passed. The runner's explicit cast checks
  also account for the two widening and one narrowing launches around
  low-precision asinh. Both shapes and both low precisions passed.
  That multi-launch path reports complete backward time.

```bash
python run-benchmark.py flaggems --op index_add --op index_add_unique --op index_add_bfloat --op index_fill_strided --op index_fill_both --replays 7
python run-benchmark.py flaggems --op index_fill_value --op index_fill_both --op asinh --dtype bf16 --check-only
(cd flaggems-vtc && PYTHONPATH=src python -m pytest -q --quick tests/test_index_{fill,add}.py)
```

### Ragged packing and grid generation

* Contiguous and trimmed nested packing use the existing component plan.
  Mask compaction retains the original device lengths and row offsets
  in place of two CPU-derived copies. Jagged packing uses the padded
  extent to bound the masked loop. Its packed values still depend on the
  actual ragged lengths. The explicit standalone backward schemas remain
  available. The four autograd paths require exactly one generated
  reverse each. Empty components, an interior ragged axis and unused
  columns are covered. The 84 nested tests passed. The contiguous
  profiler test requires two initialization calls and one reverse.
  Eliminating the zero evaluation point for value-independent maps
  would reduce that overhead. Both FP32 shapes and FP16 tails matched
  exactly. Four seven-replay timing checks passed.
* Zero padding in reflection_pad2d launches a distinct flat copy. The
  generic affine grid masks six otherwise out-of-bounds parameter loads
  in incomplete blocks. The paired shapes use whole blocks even in the
  tail case to protect the immutable reference. The fork also avoids
  division by zero on unit aligned axes and retains double coordinate
  precision for the FP64 backward contract. No generic 3D primal exists
  here. Its standalone derivative is outside this pair.
* cuDNN affine grid normally packs coordinates with an active
  `tt.join`. Reverse compilation reports “could not compute the adjoint
  for this operation”. The independent probe below joins two 32-element
  channels and fails on that operation. The general-stride stores in
  the same primal support unit strides, give identical values and pass
  the reverse check. Only the differentiation specialization selects
  those stores. Support for active join would allow the contiguous
  specialization on both paths. Large grids compare against both
  partials and final reduction. All five grid and padding comparisons
  passed both FP32 shapes. Their upstream suites had 104 passes and 31
  skips.
* In the BF16 tail of bce_logits_both the frozen input gradient has
  relative L2 error 0.0082068, above 0.008. At flat index 508 it returns
  -0.2470703125 against -0.2310137905. The handwritten code rounds the
  sigmoid and several successive operations through BF16. VTC has
  relative error 0.0017284. Both target gradients pass. The diagnostic
  retains that exact case. Paired BF16 timing remains available on the
  dense shape where both pass.

```bash
python run-benchmark.py flaggems --op nested_contig --op nested_box --op nested_mask --op nested_jagged --replays 7
python run-benchmark.py flaggems --op reflection_pad2d_copy --op affine_grid --op affine_grid_large --op cudnn_affine --op cudnn_affine_split --check-only
python benchmarks/flaggems/coordinate_probe.py join
python benchmarks/flaggems/coordinate_probe.py strided
python benchmarks/flaggems/precision_issues.py --op bce_logits_both
(cd flaggems-vtc && PYTHONPATH=src python -m pytest -q --quick tests/test_nested_{from_padded,from_padded_tensor,tensor_from_mask}.py tests/test_{affine_grid_generator,cudnn_affine_grid_generator,reflection_pad2d}{,_backward}.py)
```

### Grid samplers and distances

* The two-dimensional generic sampler keeps the original 1024-wide
  tile. A positive remainder is expressed with the quotient already
  computed in the reflection path. Clip the coordinate before the
  border taps and use the constant branch at exact endpoints. The 3D
  version specializes the channel loop and folds reflected coordinates
  with the same period of four. Both preserve the output mask contract.
  The generic 2D API rejects bicubic backward upstream. The benchmark
  covers both image and coordinate VJPs, including zero coordinate
  derivatives in nearest mode.
* The cuDNN-compatible sampler keeps the original spatial autotuning
  table, resetting both shadows. Use FP64 for double operands, wide
  offsets, constant zero for fully missed finite samples and the original
  bilinear weights for non-finite coordinates. This preserves which
  gradients receive NaNs. All 133 cuDNN tests passed. Generic grid tests
  passed 589 with 45 skips. Both FP32 shapes and the available FP16
  and BF16 profiles passed. Accumulating the coordinates across channels
  before writing the shadow is a future scheduling opportunity.
* The Euclidean cdist schema requests the first argument. Other orders
  delegate the original forward outside Triton. The public condensed
  distance and the separate ATen pair enumerator each have a Euclidean,
  Manhattan and general power kernel. Guard zero distances, equal
  features and unused logarithms. The public path bounds the binary
  search by the bit length of N. Its exact triangular launch makes
  both early exits redundant. Removing those guards avoids a saved
  output analysis failure. The separate ATen search stays linear.
  Fractional powers below one magnify rounding near coincident rows.
  A combined double VJP for this case passes the same close comparisons
  that the FP32 shadow missed at p = 0.5. The benchmark uses p = 1.5.
  Feature tiling in the public kernels covers columns above 1024.
  A frozen two-row example with a single difference at column 1025
  returns zero there while the separate ATen implementation and FP64
  return three. All paired shapes fit one feature tile.
* For infinite power the two distinct primals use max. The isolated
  probe has a seed of 3. At three ties torch.pdist returns (3, −3, 3)
  and VTC returns (1, −1, 1). The ATen convention cannot be recovered
  by ordinary differentiation of the maximum. Both APIs explicitly
  warn on the unported infinity paths. They do not enter the comparison.
  The guarded version of the same isolated probe fails earlier with
  `saved-output-args requires known pointer accesses`. A more precise
  analysis of control flow around a single write could remove the
  need to simplify the guarded indexing.
* The first distance run passed 203 tests. All 60 tests of the separate
  ATen forward and backward suites passed again after porting those
  kernels. Seven finite-distance cases passed both FP32 profiles. A
  seven-replay smoke covered three of these, three samplers and the
  split cuDNN affine reduction.

```bash
python run-benchmark.py flaggems --op pdist --op aten_pdist_general --op cdist --op grid_2d_reflect --op grid_3d --op cudnn_grid --op cudnn_affine_split --replays 7
python run-benchmark.py flaggems --op pdist_l1 --op pdist_general --op aten_pdist --op aten_pdist_l1 --op grid_2d --op grid_2d_border --op grid_2d_nearest --op grid_3d_reflect --check-only
python benchmarks/flaggems/distance_probe.py ties
python benchmarks/flaggems/distance_probe.py guard
python benchmarks/flaggems/reference_issues.py
(cd flaggems-vtc && PYTHONPATH=src python -m pytest -q --quick tests/test_{pdist,cdist}{,_forward,_backward}.py)
(cd flaggems-vtc && PYTHONPATH=src python -m pytest -q --quick tests/test_{grid_sampler_2d,grid_sampler_3d,cudnn_grid_sampler}{,_backward}.py tests/test_grid_sampler.py)
```

## Resizing, signs and scaled magnitudes

* Bicubic sampling uses the original row interpolation and the five forward
  configurations. A small gather takes one handwritten launch. A wide
  output takes two, one per axis. Both use a single VTC reverse. Specialize
  the coordinate precision and represent the cubic polynomial in Horner
  form. Match the explicit inverse scales when the output size is supplied
  too, and honor the exact copy case. For deterministic algorithms traverse
  each plane serially so no programs compete for a source pixel. This is
  a correctness path and a scheduling opportunity. The bicubic backward
  file passed 854 checks with four skips.
* On a single row, a scalar program ID can fold to zero. With fast math,
  a zero filter coefficient times an infinite cotangent then gives zero
  instead of NaN. The independent `row` probe below reproduces the loss
  of the IEEE product. Decoding the same row from flat pixel indices
  (`pixel`) passes. Only the singleton-height path needs this workaround.
* Each antialiased filter has separate enlargement and general kernels.
  Bound the grid-stride and plane loops, specialize the support dimensions
  and guard stores for the bicubic modulo-addressed tiles. The generated
  reverses use FP32 accumulators reset between tuning candidates. The
  original tuning space remains intact. These cases compare to the fused
  backward. A hand dispatch to matrix multiplication for other sizes is
  outside these timings. All 112 quick checks passed. Both sides passed
  the six resizing comparisons in FP32 (two shapes), FP16 and BF16 (tail).
* Real phase is locally constant. The frozen angle backward needs explicit
  constexpr tuple bindings on this Triton. Complex angle calls external
  atan2 and is blocked separately. Both tensor and scalar copysign now
  express the zero-magnitude case as positive zero before selecting the
  sign bit. This preserves signed output and the zero subgradient.
  The quick sign and angle run passed 107 checks.
* Hypot differentiates both components in one launch against two hand
  launches. Use complementary selections on equal magnitudes, preserve the
  scaled finite formula and use the unscaled norm at zero and infinity.
  The library-free origin probe reports (0, 0) for sqrt of the sum of
  squares where autograd gives two NaNs. Using reciprocal rsqrt only
  for the exceptional norm restores those singular derivatives.
  This is a numerical convention to investigate in the sqrt rule. The
  final operator passed 21 quick checks including special values. The
  comparison includes ties and the tests check each active subset.

```bash
python benchmarks/flaggems/zero_weight_probe.py row
python benchmarks/flaggems/zero_weight_probe.py pixel
python benchmarks/flaggems/origin_probe.py
python benchmarks/flaggems/external_calls.py angle_func
python run-benchmark.py flaggems --check-only --op bicubic bicubic_wide bilinear_aa bilinear_aa_down bicubic_aa bicubic_aa_down
python run-benchmark.py flaggems --check-only --op angle_real copysign copysign_scalar hypot
```

## Inner products and hinge losses

* The FP32 vdot uses an atomic result with a private cotangent. Set masked
  inputs to zero explicitly. The other real and complex kernels each
  have a second linear reduction. Linearize that reduction at zero,
  then send its generated cotangent to the original contraction. Resolve
  lazy views and preserve positive strides in the gradient storage.
  Both operands, the conjugation convention, and real and imaginary
  components of the complex scalar seed are checked. All 366 tests passed.
* The frozen real staged path allocates min(1024, number of blocks)
  partial sums but launches one program per block. On NVIDIA a length
  of 1,048,577 uses 1,025 blocks of 1,024 and would store to index
  1,024 in a buffer of length 1,024. This is a caller-side bounds
  issue. The fork caps both the launch and the final fold at the actual
  allocation, letting the grid-stride loop process another pass. The
  regression runs only on the corrected checkout. Both benchmark shapes
  are within the original allocation. Keep FP64 accumulation for FP64
  and complex128 inputs on the fork.
* The unreduced generic multi-margin loss compares one row kernel on
  each side. Its mean adds a generated pullback of the scalar fold.
  Specialize row and class bounds while retaining target assertions,
  the strict hinge and the output overload. The Hygon and MThreads
  kernels are distinct. The full file passed 419 tests with 16 skips.
* Multilabel margin normally launches a membership and gradient kernel.
  The generated route differentiates the row loss, optional partial fold
  and optional scalar reduction. Use one masked prefix loop for every
  target count, including duplicates, preserving the first terminator
  and the input precision of each hinge. The class grid covers the class
  axis once, so each program handles its assigned tile directly.
  The original single-entry optimization puts a loop under a conditional.
  A standalone example with a fixed bound reproduces
  `'scf.yield' op unsupported use of a Triton tape`. Removing the branch
  passes. Support for internal loop scratch across a conditional would
  let callers retain the short path. All 2,236 full-file checks passed.
* The labelled losses use quarter-spaced coordinates so exact hinges
  occur at every precision. Both arms passed FP32 tail and dense and
  FP16 and BF16 tail. The three vdot cases passed both shapes, including
  FP16 on the staged real path, which also passed BF16 tail.

```bash
python benchmarks/flaggems/conditional_probe.py branch
python benchmarks/flaggems/conditional_probe.py loop
python run-benchmark.py flaggems --check-only --op vdot vdot_staged vdot_complex
python run-benchmark.py flaggems --check-only --op multi_margin multi_margin_mean multilabel_margin multilabel_margin_split multilabel_margin_mean
(cd flaggems-vtc && PYTHONPATH=src python -m pytest -q tests/test_vdot_backward.py -k partial_limit)
```

## Recurrent gates and segment reductions

* The differentiable allocating GRU and LSTM calls now launch the cell
  primal and use VTC in backward. Standalone ATen workspace-only backward
  entry points lack the input gates. They remain independent APIs and are
  not used by the generated route. The GRU workspace and the LSTM cell
  state and workspace are real saved results in FP32 and FP64. With low
  precision inputs use combined reverse in FP32 for the shared bias
  accumulators. The workspace is passive. Check every output including
  the workspace, both LSTM cotangents together, gates alone, state alone,
  and all inputs including both biases.
* The two bias-free comparisons have one launch on each side. The hand
  GRU bias gradient adds one kernel for a small batch or two at 512 rows
  and above. The LSTM bias adds one. These are complete backward timings.
  All five cases pass FP32 at both shapes and FP16 and BF16 at tail.
  All 323 cell tests passed.
* The frozen LSTM grid covers at most 128 hidden columns, assumes packed
  storage and accumulates in FP32 even for double inputs. For width 149
  the sentinel probe reports 42 unwritten elements in each state and 168
  in the workspace across two rows. Width 128 has none. The fork launches
  a second grid dimension over the original tiles, packs noncontiguous
  inputs and preserves FP64. Timed widths are 73 and 128 on both sides.
* VTC handles the single precision tanh here. The standalone FP64 test
  fails with `no reverse derivative for external function __nv_tanh`.
  A double-precision primal using a nonpositive exponential avoids
  overflow and passes. A direct external rule would preserve the original
  intrinsic on the double GRU path.
* Segment sum, mean and product each have a contiguous uniform kernel,
  a uniform kernel for a trailing dimension, and a general offsets kernel.
  All nine comparisons passed FP32 tail and dense and FP16 and BF16 tail.
  The full test file passed 530 checks. The general product uses a counted
  loop bounded by the axis length. Without that explicit maximum the
  independent probe reports `cannot prove a constant upper bound for Triton
  tape length`. The bound is valid for all legal offsets. Empty mean
  segments without an initial value return a constant NaN. Uniform
  products include zeros. The length-to-offset conversion is separate
  passive preprocessing. The general benchmark supplies offsets directly.
* The same three definitions also have min/max specializations. The
  existing tie convention is nonlinear in the seed. On CPU FP64 with
  two equal inputs PyTorch gives [0.5, 0.5] for +1 and [-1, -1] for −1.
  These two specializations retain the existing separate implementation
  and are excluded from VTC comparisons. Unit lengths and the host
  uniform route above 1,024 elements per segment have no corresponding
  Triton primal in this file.

```bash
python benchmarks/flaggems/cell_probe.py
python benchmarks/flaggems/tanh_probe.py intrinsic
python benchmarks/flaggems/tanh_probe.py bounded
python benchmarks/flaggems/segment_probe.py ties
python benchmarks/flaggems/segment_probe.py unbounded
python benchmarks/flaggems/segment_probe.py bounded
python run-benchmark.py flaggems --check-only --op gru_cell gru_cell_bias gru_cell_large lstm_cell lstm_cell_bias
python run-benchmark.py flaggems --check-only --op segment_offsets_prod segment_flat_mean segment_inner_sum
```

### Elementwise and reduced extrema

The eight elementwise cases and seven reduction cases passed on both arms
in FP32 (tail and dense) and in FP16 and BF16 (tail). The four elementwise
test files passed 1,128 tests with two skips. The paired-extrema suite passed
287 with 94 skips. A separate clean clone at the earlier 49e0fa1 checkpoint
also passed both arms of all 397 default comparisons.

* Maximum and minimum use a symmetric midpoint at equal floating values.
  Their NaN branch returns the sum, consistent with both operands receiving
  the seed. Fmax and fmin instead select a single operand, including the
  left one for equal non-NaNs. The scalar maximum uses a passive CPU scalar.
* Amax, amin and aminmax reduce a row in the original tuned tiles. The
  final value is the mean of the valid tied extrema. A nested extremum
  can otherwise assign unequal shares when ties span tiles. The profiler
  checks one generated reverse and its separate zero initialization. The
  saved values and original launch geometry suffice for autograd.
* The two-stage global variants, including the distinct legacy
  `_aminmax`, weight each partial by its multiplicity. Partial values and
  counts are temporary and recomputed locally for reverse. No tape crosses
  calls. Explicit zero-aware selection avoids counting the padding when all
  valid values equal the neutral infinity. A direct FP64-to-FP8 store in
  the new fold failed with an unsupported rounding mode. Restoring the
  original FP8-only primal route passed all 120 upstream FP8 cases on both
  arms. FP8 is outside the derivative comparison.
* A flat padded max over five negative infinities and three masked lanes
  gives 0.625 per real input with seed 5 instead of 1. The AD rule sees
  all eight equal lanes. The caller must distinguish padding from valid
  lanes. Integer conversion of a comparison in a differentiable divisor
  also fails activity analysis. A floating select over the same predicate
  passes. A compiler optimization could recognize a passive mask count
  and fuse a valid-only tie reduction, avoiding a second pass.

The first two probe commands exercise the limitations. The third is the
caller solution.

```bash
python benchmarks/flaggems/extrema_probe.py flat
python benchmarks/flaggems/extrema_probe.py integer
python benchmarks/flaggems/extrema_probe.py float
python benchmarks/flaggems/reduction_probes.py nested_ties
python run-benchmark.py flaggems --check-only --op maximum maximum_other minimum_strided fmax fmin
python run-benchmark.py flaggems --check-only --op amax amin_full aminmax aminmax_full aminmax_legacy
```

### Global and indexed max and min

All 12 comparisons passed FP32 tail and dense and FP16 and BF16 tail.
The global tests passed 93 with 60 skips. The dimension and selection
tests passed 209 with 102 skips. The two selections overlap on the
autograd dispatch and a few explicit test names.

* The original NVIDIA cutoff is 4,096 elements. An unpadded mean of all
  winners gives equal shares for a short flat reduction. For longer
  inputs the first pass emits a peak, count and **unnormalized** sum of
  winners. The second pass divides once over all winners. An earlier
  attempt to weight local means rounded tied FP32 gradients differently
  for different tile populations. The new cases check exact uniformity.
  Reverse replays the first pass. Both handwritten paths use two launches.
  The standalone evenly-distribute utility can also receive a value
  unrelated to a maximum. Only calls from the max API have a known primal
  and use the generated code. Neither timed max route uses that utility's
  arbitrary-scalar implementation.
* Global max propagates a NaN and splits the seed over NaNs. The frozen
  global min drops NaNs in mixed input. Its upstream
  `test_min_backward_nan_forward_gap` explicitly checks this difference
  from PyTorch. Preserve this original behavior and compare ordinary
  and tied finite inputs to PyTorch in the performance cases.
* Dimension variants keep the original first-winner index calculation.
  The value is read at that index. The same primal also accepts the
  already selected index for its value-only path. VTC sees a passive
  index input in that specialization. Max already saves the value and
  min saves only the index and point. Both keep the same saves. The
  generic max case uses explicit forward and backward calls because its
  autograd wrapper makes the input contiguous before dispatch. Both
  generic primals retain the row tuner. The merge cases replay partials.
  The runner compares every index exactly, including shape and dtype.
* With direct joint reduction, VTC reports that only single-input
  floating add, multiply, min and max reductions are supported. Scalar
  indexing works after reading the selected value, but vector indices
  still trigger an adjoint request for `arith.extsi` on the integer
  component. Supplying the saved indices as passive inputs succeeds.
  A compiler rule for inactive index results could make this automatic.

```bash
python benchmarks/flaggems/arg_probe.py direct
python benchmarks/flaggems/arg_probe.py read
python benchmarks/flaggems/arg_probe.py vector
python benchmarks/flaggems/arg_probe.py reuse
python run-benchmark.py flaggems --op max min max_staged min_staged --check-only
python run-benchmark.py flaggems --op max_dim_rows min_dim_inner max_dim_merge min_dim_generic --check-only
(cd flaggems-vtc && PYTHONPATH=src python -m pytest -q tests/test_min.py -k nan_forward_gap)
```

A full combined rerun of the previous three extrema files passed 965,
skipped 119 and failed two profiling assertions with empty event lists.
All three profiling assertions passed together in a fresh process. The
full amax file passed 52 with 25 skipped on its own. Numerical tests
passed throughout. The frozen amax backward requires explicit constexpr
tuples on this Triton build, handled by the runner's host adapter.

```bash
(cd flaggems-vtc && PYTHONPATH=src python -m pytest -q tests/test_{amin,amax,aminmax}.py -k single_kernel)
```

### Selected pooling values and standalone bitonic sort

The ten comparisons here passed FP32 tail and dense and FP16 and BF16
tail on both arms. The ordinary pooling files passed 78 tests with 11
skips, adaptive 2D passed 31, fractional pooling passed 32 with six skips,
and the selected adaptive 3D tests passed 65 with one skip. The full
sort backward file passed 88, including the native-compute guard.

* Both ordinary max pools, both fractional pools and adaptive 2D read
  each winning input using the position already returned by the primal.
  The reverse specialization accepts those positions. It needs neither
  window sampling nor an extra tape. The forward tuners remain in place.
  Standalone backward has no forward configuration object and uses a
  16 × 16 tile. Narrow inputs and cotangents are packed as FP32 for
  overlapping contributions, with a final conversion to the caller dtype.
  This also avoids the native FP16 accumulation order in fractional 3D.
  These copies are part of the low-precision backward scope.
* Fractional 2D takes H,W samples. PyTorch takes W,H for that operator.
  On a frozen 9 × 9 increasing input, kernel 3, output 5 × 5 and samples
  (0.125, 0.5), passing identical samples to native PyTorch mismatches
  16 of 25 positions. Reordering only the PyTorch arguments fixes all
  16. The two FlagGems arms see identical samples. The 3D order already
  agrees. Each benchmark interval ratio is exactly 3/2 with samples in
  multiples of 1/8.
* Adaptive 3D uses the direct scan, the cooperative global scan, or a
  separate depth reduction. Identity only emits indices. The fourth
  case exercises depth followed by spatial pooling. It verifies the
  additional passive position merge and replays the depth partials.
  The test makes the winning depth unambiguous to avoid comparing
  different tie orders between a flat traversal and the two-pass primal.
* The frozen public sort uses radix passes. The single-kernel case
  explicitly invokes the existing bitonic `sort_kernel`. Values come
  from the winning permutation in both the indexed specialization and
  full bitonic route. The public radix autograd binding uses this same
  value selection with its saved permutation, so inputs can still be
  mutated after forward. No radix performance result is inferred.
  Unaligned seeds would trigger a native clone in the VTC binding.
  Pack them with the existing Triton copy kernel to satisfy the library
  execution contract. Regular aligned seeds need no copy.

```bash
python benchmarks/flaggems/pooling_probe.py
python run-benchmark.py flaggems --op max_pool2d max_pool3d adaptive_max_pool2d --check-only
python run-benchmark.py flaggems --op fractional_max_pool2d fractional_max_pool3d --check-only
python run-benchmark.py flaggems --op adaptive_max_pool3d_depth adaptive_max_pool3d_depth_spatial --check-only
python run-benchmark.py flaggems --op max_dim_rows sort_bitonic --replays 7
(cd flaggems-vtc && PYTHONPATH=src python -m pytest -q tests/test_sort_backward.py)
```

## Top-k and indexed writes

* Six top-k entry definitions cover single-stage, independent chunk
  selection and the final merge. Each has a separate runtime-size entry
  primarily used on T-Head. Those three entries are invoked directly on
  CUDA. This checks the code paths without claiming hardware coverage.
  The bitonic order and iterative searches are unchanged. The selected
  value is now read at the selected position. The merge uses a global
  input read, leaving chunk candidates passive. The original saved
  indices suffice to specialize the same load in reverse. No candidate
  buffer is retained. The chunk test defines its own output as the
  concatenated local winners. The merge test also checks a short final
  chunk. All six check values and exact indices. The manual VJP is
  zero fill, copy and a rank-generated scatter in each case. The full
  upstream top-k files gave 139 passes and 77 skips.
* For source-only scatter the upstream short-row plan also writes an
  unused base gradient. Both implementations launch once. For two active
  inputs the longer case compares copy, clear and gather against a private
  seed copy and two applications of reverse mode to the same primal.
  This separation matters even for equal updates. When a destination
  repeats across programs, differentiating with a single read-write
  shadow may consume a source seed too early. A three-row experiment
  with 8,193 repeated updates per row produced only 8,194 of 24,579
  expected nonzero source gradients in one run. With independent source
  (preserved seed) and base (read-write shadow) activities every source
  receives its cotangent, as specified by the library. This is an alias
  and caller-contract issue. The regression exercises 1,025 updates.
* Scatter add exposes the cached rank specialization and its heuristics
  without a new forward launch. Reverse uses the FP32 accumulator when
  the input is half precision. Its private shadow supplies the initial
  accumulator's gradient. The direct backward API masks invalid indices
  while the original forward still asserts on them. The template is
  counted once across rank instantiations. The two upstream backward
  files together passed 1,045 tests.
* All nine comparisons passed FP32, FP16 and BF16 tail checks and
  dense FP32. Run from the benchmark repository with both submodules.

```sh
python run-benchmark.py flaggems --op topk_single topk_chunk topk_merge --check-only
python run-benchmark.py flaggems --op topk_single_runtime topk_chunk_runtime topk_merge_runtime --check-only
python run-benchmark.py flaggems --op scatter_set_source scatter_set scatter_add --check-only
(cd flaggems-vtc && PYTHONPATH=src python -m pytest -q tests/test_topk{,_backward}.py)
(cd flaggems-vtc && PYTHONPATH=src python -m pytest -q tests/test_scatter{,_add}_backward.py)
```

### Wide log-sum-exp regression

At [the 379-definition checkpoint](https://github.com/vimarsh6739/vtc-bench/commit/49e0fa1)
all 397 default comparisons passed from clean pins. The dense run exposed
one failure, in the inner log-sum-exp at 32 by 4,096. With the default
seed its FP32 input gradient had relative L2 2.65e-6 and peak 1.15e-5
against double autograd. The peak limit is 1e-5. The stabilizing shift
cancels algebraically but differentiating both occurrences can leave an
error at a winning lane. The revised reverse specialization also reads
the same input as a passive stabilizer. This preserves the forward
values, original tiling and saved output. It introduces no extra
saved tensor. The dense gradient now has L2 9.65e-8 and peak 1.09e-7.
Recognizing a shift-invariant expression is a possible numerical
optimization. The quick log-sum-exp and scatter files gave 308 passes
with 81 skips.

```sh
python run-benchmark.py flaggems --op logsumexp_wide --config dense --seed 42 --check-only
(cd flaggems-vtc && PYTHONPATH=src python -m pytest -q tests/test_logsumexp.py -k wide_cancellation)
```

The FP16 tail wide manual derivative still fails FP64 (relative L2
0.00265). At BF16 the frozen row, wide and multi-axis results all fail.
The generated arm passes these four cases. Rounding only the true wide
log-sum-exp to FP16 or BF16, then evaluating the saved-output expression
in double and rounding its result, already gives relative L2 0.00226 or
0.02284. This accounts for most of the frozen errors even with perfect
transcendentals. Keep the failures visible when requesting these dtypes.

```sh
python run-benchmark.py flaggems --op logsumexp_wide --dtype fp16 --check-only
python run-benchmark.py flaggems --op logsumexp logsumexp_wide logsumexp_multi --dtype bf16 --check-only
```

## Scatter reductions

Eight primal definitions, nine comparisons. These use the explicit
`scatter_reduce_vtc` entry and the distinct `scatter_reduce_prod_scan_vtc`.
Unsupported dispatches raise an exception. The original registration
continues to expose the entire unmodified handwritten backward API.
All nine cases passed FP32, FP16 and BF16 tail checks and dense FP32.

* The scalar case measures product. Scalar sum and mean are also tested.
  An included maximum or minimum tie is represented in the primal as
  the midpoint of the two equal values. For **excluded** self in scalar
  extrema, ATen and the frozen implementation count the excluded base
  in ties. With x = src = 1.5, index 0, include_self=False and a unit
  seed, double autograd returns (0, 0.5). The function is simply the
  source. Differencing at ±1e-5 yields source slope 1.00000000000655.
  Excluded scalar extrema are explicitly unsupported.
* Short-row gather products, atomic row sums and atomic row means use
  the original forward, with and without the base. Their tests include
  omitted activities, untouched columns, retained backward, and zero
  factors. For fused atomic rows the generated launch uses one warp.
  The two primal barriers appear in TTIR. The reverse has **no barrier**
  between accumulation into the shadow and the indirect read of that
  shadow. Four warps in the standalone probe gave 12,608 wrong source
  derivatives out of 32,768 on one run. The exact number varies. One
  warp passed ten seeds. This is a synchronization correctness issue for
  central compiler work. The forward retains its original configuration.
* Generic 2D and higher-rank sum and mean entries cover include_self=True
  on ranks 1 through 5. For mean the frozen host divides by the count and
  selects the result wherever the count is positive. Every count is at
  least one in this specialization. Use the existing FlagGems division,
  replay the primal to reconstruct counts and run both generated VJPs.
  The generic excluded-base host blend and higher-rank repacking remain
  outside these comparisons. The mask, claim and lock variants need
  separate work. 913 full backward tests passed before adding the scan.
* The explicit inclusive product scan is the in-accumulator path, which
  can be invoked separately on CUDA. It never replaces the product CAS
  entry. Its six additional tests check active inputs independently,
  zeros and a second partially populated tile. An FP32 accumulator holds
  the true initial base. Its shadow starts with the cotangent.
* The 2D and ND compare-and-swap products fail reverse compilation on
  the active floating pointer cast to an integer pointer. Both generic
  atomic extrema fail on the non-additive atomic update and bitcasts
  (also relevant to fused atomic rows). Four separate definitions are
  recorded in [blockers.csv](blockers.csv). The standalone probe uses
  distinct destinations, so no tie or racing writer is needed.

```sh
python run-benchmark.py flaggems --op scatter_reduce_scalar scatter_reduce_gather scatter_reduce_prod_scan --check-only
python run-benchmark.py flaggems --op scatter_reduce_row scatter_reduce_row_mean --check-only
python run-benchmark.py flaggems --op scatter_reduce_sum_2d scatter_reduce_sum_nd --check-only
python run-benchmark.py flaggems --op scatter_reduce_mean_2d scatter_reduce_mean_nd --check-only
(cd flaggems-vtc && PYTHONPATH=src python -m pytest -q tests/test_scatter_reduce_backward.py)
python benchmarks/flaggems/scatter_probe.py --warps 1
# Expected failures on the pinned compiler
python benchmarks/flaggems/scatter_probe.py --warps 4
python benchmarks/flaggems/atomic_probe.py prod
python benchmarks/flaggems/atomic_probe.py amax
python benchmarks/flaggems/atomic_probe.py amin
```

## Median selection and ties

Eight definitions cover eleven single-kernel comparisons. The indexed
API retains its indices. Each primal now chooses a position, then reads
the value at that position. A constexpr flag reuses the saved positions
for reverse mode. The short dimension and sorting comparisons explicitly
invoke floating kernels that are usually bypassed by key selection. FP16
and BF16 share two definitions. The two FP32 entries and the FP64 row
entry use their own key comparators. The non-contiguous axis route moves
the packed gradient back into input order.

Global reduction has a different tie convention. The VTC entry
`median_vtc` covers single-program floating key selection. It uses
the original stored scalar as a passive selector and takes the centered
mean of all samples equal to that scalar. This preserves the selected
finite value and splits the cotangent equally. The explicit flat sorting
entry uses the same formulation. Tests include several NaNs, infinities
and repeated finite values. Global multi-launch radix, which reconstructs
the median from integer key bytes without an active floating input at
finalization, is outside that entry. Its original API remains available.

A direct conversion of the selected boolean vector to FP64 makes
`arith.uitofp` active and fails TTIR reverse mode on the pinned compiler.
The equivalent floating selection of ones and zeros gives a passive
count. This is a candidate for an activity analysis improvement. The
standalone extrema probe reproduces the distinction.

The four quick median suites gave 1,194 passes and one skip during
indexed integration. The final non-quick backward and VTC selection
gave 157 passes and 12 skips. Default and dense profiles passed on
both checkouts. The BF16 direct, sorting, low-precision row and strided,
small flat and global row variants passed separately.

```sh
python run-benchmark.py flaggems --op median_direct median_sort median_rows median_strided median_rows_half median_strided_half median_rows_double --check-only
python run-benchmark.py flaggems --op median_flat median_global median_global_half median_global_double --config dense --check-only
(cd flaggems-vtc && PYTHONPATH=src python -m pytest -q tests/test_median.py tests/test_median_dim.py -k 'backward or vtc')
python benchmarks/flaggems/extrema_probe.py uitofp
python benchmarks/flaggems/extrema_probe.py float
```

## NaN-aware median and cumulative extrema

* Short sample selection and CUDA radix selection now load the selected
  position in the primal. Indexed reverse mode uses the exact public
  positions. One- and multi-axis views are restored after the call.
  A row of NaNs has no unique position. Both FlagGems algorithms return
  position zero. In a 31-element all-NaN row, CPU PyTorch returned 21.
  The test requires zero in this case and differentiates the first
  sample independently. All rows with a unique answer check the exact
  PyTorch position. The runner uses NaNs and unique finite samples for
  the indexed cases, with eager GPU event sums because the frozen
  backward builds device metadata on the host.
* The global `nanmedian_vtc` entry uses the original selector and
  the centered mean of equal samples. It is limited to a single
  supported selector and up to 4,096 elements. Longer radix and native
  kth-value fallbacks are separate cases. Global benchmarking exercises
  ties. Nine targeted tests and the complete 394-test NaN-median run
  passed, including both power-of-two and partial tiles.
* For cumulative min and max the natural one-kernel primals are
  `scan_part_*`, both flat and batched. Both families use the same
  `cummaxmin_backward` kernels from cummax.py. Keep the existing tuple
  scan, read the selected sample, and use rightmost positions for the
  pullback. Repeated positions accumulate in FP32, with FlagGems casts
  for half inputs. The shared API only has the final indices, so it
  can also use fixed-position reads across tile boundaries. The min
  benchmarks explicitly use the min definitions. The full two-file
  run passed 178 tests. All eight comparisons in this section passed
  tail FP32, FP16, BF16 and dense FP32.

```sh
python run-benchmark.py flaggems --op nanmedian_small nanmedian_global nanmedian_radix nanmedian_radix_global --check-only
python run-benchmark.py flaggems --op cummax cummin cummax_abc cummin_abc --check-only
(cd flaggems-vtc && PYTHONPATH=src python -m pytest -q tests/test_nanmedian{,_backward}.py tests/test_cum{max,min}.py)
python run-benchmark.py flaggems --op median_global scatter_reduce_row scatter_reduce_mean_nd topk_single --replays 7
```

## Partial reductions and two-level cumulative scans

* The four `*_part*` cases isolate the rightmost partial maximum or
  minimum of one sequence or a batch. Compare the partial VJP to
  the indexed max or min backward at the same location. FP64
  cumulative extrema at the final sample independently check the
  rightmost tie choice. FP32 is the partial workspace dtype.
* The frozen partial kernels can return a position past the end of
  an incomplete tile. For 239 copies of negative infinity in max or
  positive infinity in min with block size 128, the second tile picks
  255 instead of 238, in either layout. The padding carried valid-looking
  offsets that won a rightmost tie. The fork excludes padded candidates
  before using the selected input load. This observation is specific
  to the intermediate indices. It need not affect the final public prefix.
* The four `*_staged*` cases exercise the original two-level graph.
  The carry now selects the value with the same predicate as its
  position. For the VJP, the final position tells which input won.
  Replay the partial reduction, local scans and prefix scan, then
  reverse the carry and both scans before adding the partial VJP to
  the same input shadow. Prefix replay reads the input positions
  explicitly where the original aliased their output. No intermediate
  from forward is retained. Both profiles use whole tiles for fixed
  launch counting. The fork tests also cover incomplete tiles and
  winners that change on equality. Deeper recursion is outside this
  staged entry point. The public backward can use final indices alone.
* The full two-file suite passed 190 tests. Both stress tests now
  require exact equality for signed binary fractions. A single sample
  can receive thousands of cotangents, so unquantized random data
  previously gave order-dependent differences up to 2.2e-5 in
  per-element assertions. The runner still uses random cotangents
  and unchanged error limits. All eight comparisons passed FP32 in
  both profiles. All staged cases also passed tail FP16 and BF16.
  Repeated-position atomic scheduling is worth studying centrally.

```sh
python benchmarks/flaggems/cumulative_probe.py ref   # fails at the frozen revision
python benchmarks/flaggems/cumulative_probe.py vtc
python run-benchmark.py flaggems --op cummax_part cummin_part cummax_part_abc cummin_part_abc --check-only
python run-benchmark.py flaggems --op cummax_staged cummin_staged cummax_staged_abc cummin_staged_abc --check-only
(cd flaggems-vtc && PYTHONPATH=src python -m pytest -q tests/test_cum{max,min}.py)
```

## Mode, trilinear products, contractions and randomized ReLU

* **Mode** retains the radix sort and autotuned count. The last element
  of the winning run gives a position in the original input. Use an
  indexed load there, including in the saved-index specialization. The
  direct VJP needs no original values once the position is fixed. CPU
  PyTorch may select another occurrence of the same value. The oracle
  takes the CPU modal value, finds its last original occurrence and
  differentiates a gather. All three dispatches check positions exactly.
  The full test file passed 340 with seven skips.
* **Trilinear** compares the tiled product with all three operands active.
  Pass the frozen kernel's shape tuples as explicit constexpr because
  its helper reads `.value`. In the fork, preserve the forward tuning
  and compose with the sum VJP when requested. For ordinary half inputs
  the joint reverse uses FP32 through the contraction to avoid double
  rounding. For expanded half inputs ATen contracts a native pair before
  reducing. Use separate specializations of the same product, permuted
  so the appropriate pair rounds first. These extra paths and a lazy
  negative upstream view are covered by the 57 passing tests.
* **Tensordot** keeps the adjacent contracted dimensions contiguous in
  the benchmark. Compare one transposed primal per active operand to
  one reverse. The two-input case is a full comparison. The left-only
  case has one derivative launch per arm. Retain the primal tuner and
  use a 32 by 32 by 32 reverse tile. Low precision operand packs, output
  casts and the input permutations are part of backward. The three
  activity tests passed.
* **RReLU** includes the midpoint evaluation path, the two-output
  pointwise training entry and the four-group RNG entry. For pointwise
  training the public effective slopes already include ones, so a zero
  point selects the sampled branch on every lane. The fused kernel
  selects effective slopes and multiplies by them. Reuse these saved
  slopes and skip the generator in reverse. An independent CPU Philox
  replay at the CLI seed and offset 1236 checks both the output and
  slopes. Together the two full test files passed 188 with 58 skips.

All nine cases passed tail FP32, FP16 and BF16, and dense FP32. The
direct-kernel timings separate the conversion launches from the pullback.

### Reverse shared memory and scratch range

On this RTX 5090 the 128 by 128 by 32 forward tile for the 11 by 21
times 21 by 19 dot fits in 98,304 shared bytes. Reusing it for the
joint reverse requests 180,224 bytes against a 101,376-byte limit.
The standalone probe below reproduces both the failure and the passing
32-wide case. This is a resource and scheduling issue. An independently
bounded loop isolates it from a second issue in the reduced example.
With the same small runtime K and no static bound, this simplified
example reports `'memref.alloc' op Triton tape exceeds the scratch
offset range` even for tile 32. This is a compiler bound-inference
opportunity. The original tensordot kernel succeeds at tile 32 with
its existing dynamic loop.

```sh
python benchmarks/flaggems/dot_resources.py 128   # reverse exceeds shared memory
python benchmarks/flaggems/dot_resources.py 32
python benchmarks/flaggems/dot_resources.py 32 --unbounded   # scratch offset diagnostic
python run-benchmark.py flaggems --op mode mode_even mode_inner trilinear tensordot_left tensordot --check-only
python run-benchmark.py flaggems --op rrelu_eval rrelu_sampled rrelu_fused --check-only
(cd flaggems-vtc && PYTHONPATH=src python -m pytest -q tests/test_{mode,trilinear,tensordot,rrelu_with_noise,rrelu_with_noise_backward}.py)
```

### Additional contraction checks

The full tensordot suite exposed a frozen FP64 **forward** resource
issue. Even the unmodified first FP64 contraction (shape 3 by 4 by 5
and 4 by 5 by 6) dispatches a configuration requiring 262,144 shared
bytes on this card. This is outside the validated dtypes. Retain the
original forward autotuner. A five-case timing smoke including the
FP32 left-only contraction, mode, trilinear, RReLU and two-level
cummax passed with seven replays.

```sh
(cd flaggems-ref && PYTHONPATH=src python -m pytest -q 'tests/test_tensordot.py::test_tensordot[dtype3-shape_a0-shape_b0-dims_a0-dims_b0]')
python run-benchmark.py flaggems --op mode trilinear tensordot_left rrelu_fused cummax_staged_abc --replays 7
```

## Multilabel margin with explicit membership

This is the separate `multilabel_margin_loss_forward` family. The
public output includes membership. Target multiplicities and the
first sentinel must still be recovered. The fused row recomputes the
prefix inline. For large class counts the runner accounts for one
replay of the length pass. No additional tensor survives the forward.

* `ml_forward` checks both public outputs and the one-to-one row VJP,
  including repeated targets, a premature sentinel and zero margins.
  The fused branch already requires at most 256 classes. Exposing the
  bound and assigning one reverse program per row avoids an unbounded
  tape diagnostic. `ml_forward_mean` adds the scalar reduction.
* `ml_rows` and `ml_tiles` isolate both linear folds against the
  original mean backward entries. For 1024 classes there are exactly
  eight class tiles times 128 target tiles per row. This makes the
  partial divisor the arithmetic mean denominator. Both standalone
  cases use the FP32 workspace dtype.
* `ml_forward_tiles` covers the large-class graph and
  `ml_forward_classes` directly dispatches the alternate generic
  class-only layout on CUDA with independently prepared membership
  and lengths. This does not establish hardware coverage on Ascend.
  The public backward uses VTC in either layout. The old profiler
  assertion for a single handwritten mean was replaced by assertions
  for exactly one reverse per primal stage and no handwritten kernel.
* Keeping the data-dependent empty-tile skip around the class loop
  produced `'memref.cast' op unsupported use of a Triton tape`. The
  reduced example below fails even with a bound. The reverse drops
  the redundant skip and uses the existing per-pair mask, preserving
  the original forward. Handling nested control flow in the compiler
  could retain the skip. Both FP32 profiles passed for all six cases.
  All three public operator cases also passed FP16 and BF16. The full
  upstream file including fork tests passed 128 tests.

```sh
python benchmarks/flaggems/margin_probe.py skip     # tape cast error
python benchmarks/flaggems/margin_probe.py bounded  # same diagnostic
python benchmarks/flaggems/margin_probe.py mask
python run-benchmark.py flaggems --op ml_rows ml_tiles ml_forward ml_forward_mean ml_forward_tiles ml_forward_classes --check-only
(cd flaggems-vtc && PYTHONPATH=src python -m pytest -q tests/test_multilabel_margin_loss_forward.py)
```

## Precision follow-ups

* The full tensordot suite passed 117 cases. The other 29 were FP64
  forward resource failures. With a diagnostic-only 32 by 32 by 32 tile
  on the same first case, the frozen primal uses 32,768 shared bytes
  and both VTC gradients pass the FP64 checks. This points to candidate
  selection in the original tuner. No tile override enters the benchmark.
* The BF16 tail sweep through definition 379 passed all 345 eligible
  generated arms. Four handwritten log-sum-exp derivatives exceeded
  the FP64 error budget. Relative L2 was 0.01157 for `logsumexp`,
  0.02518 for `logsumexp_wide`, 0.00898 for `logsumexp_multi` and
  0.01021 for `special_logsumexp`. These failures remain visible.

```sh
python benchmarks/flaggems/tensordot_probe.py
python run-benchmark.py flaggems --op logsumexp logsumexp_wide logsumexp_multi special_logsumexp --dtype bf16 --check-only
```

## Scaling by powers of two

Four ldexp definitions cover real scales and both components of
complex mantissas in single and double precision. A real exponent can
be active independently. Complex dispatch has the original
mantissa-only contract. Each generated pullback replaces the original
scale call plus native multiplications. Compare full backwards only.
Repairing signed zero unconditionally with a bit constant erased the
slope at zero. Repair only a wrong sign and keep the original product
otherwise. All 75 fork tests passed, including broadcast and repeated
seeds. Both runner profiles passed. The real FP32 definition also
passed FP16 and BF16 storage.

Discrete exponents remain passive. The original integer kernels still
run in forward and count as two **blocked** definitions. One uses a
bitcast on active values and one calls an unsupported external
function. Reverse uses the existing floating exponent primal on the
same exponent after the original integer conversion. Check the
continuous function directly. On CPU and GPU, native autograd for
integer powers at negative exponents can return zero. The derivative
of scaling by two to the power −2 with respect to the mantissa is ¼.

```sh
python run-benchmark.py flaggems --op ldexp ldexp_double ldexp_complex ldexp_complex_double --check-only
(cd flaggems-vtc && PYTHONPATH=src python -m pytest -q tests/test_ldexp.py)
python benchmarks/flaggems/ldexp_probe.py oracle
python benchmarks/flaggems/ldexp_probe.py bits       # active bitcast
python benchmarks/flaggems/ldexp_probe.py libdevice  # __nv_ldexp
```

## Bessel functions and the normal log CDF

* I0, I1 and scaled I0 now use strong zero for inactive singular
  asymptotes. Scaled I0 selects the symmetric subgradient at zero in
  the primal. I1 keeps the linear term on NaN inputs and uses widened
  Triton exp in reverse at large magnitudes. The double reverse path
  uses the existing portable series instead of the CUDA Bessel call.
* The FP32 log CDF uses its public saved output. Use erf for
  |x| ≤ 2 to avoid a slope error and cancellation on subtraction. Clamp
  only the saturated positive end at 16 to keep unused branches finite.
  At −80, an 80-digit derivative of log(erfc(−x/√2)/2) is
  80.01249609679823. VTC returns 80.0124969, the original kernel
  80.0048065 and native FP32 80.0048141. The upstream edge test uses
  FP64 autograd at its original tolerance. The negative tail loses
  accuracy if the rounded log CDF is exponentiated in the derivative.
* The seven upstream files including fork tests passed 186 cases.
  Separate erfc and erfcx kernels still need AD support for the
  libdevice calls. See the standalone reproducers in the blocker list.

```sh
python run-benchmark.py flaggems --op i0 special_i1 special_i0e special_log_ndtr --check-only
(cd flaggems-vtc && PYTHONPATH=src python -m pytest -q tests/test_{i0,special_i1,special_i1_backward,special_i0e,special_i0e_backward,special_log_ndtr,special_log_ndtr_backward}.py)
python benchmarks/flaggems/cdf_probe.py ref
python benchmarks/flaggems/cdf_probe.py vtc
python benchmarks/flaggems/external_calls.py _erfc_kernel
python benchmarks/flaggems/external_calls.py special_erfcx_func
```

## Digamma, psi and higher polygamma orders

The separate digamma bridge calls a different kernel from polygamma
order zero. The former had a layout bug. A packed input and flat
stores into a preserved transpose reshuffled values. At shape 4 by 3
the frozen transpose has maximum absolute error 1.218 against CPU
FP64, while its packed input and both layouts on the fork give
2.46e-7 or better. Return packed values for the packed kernel.
The frozen benchmark uses a contiguous input. Keep the reflection active
at negative integer poles and the signed reciprocal at zero.

* Four psi kernels cover single and double accumulation on flat and
  non-contiguous data. For reverse, portable division and a compensated
  sine/cosine quotient evaluate the same reflection. The shortcut
  returning a constant at exactly 10 would discard the slope. Preserve
  the recurrence there. The original strided grid uses its second
  dimension to carry rank, redundantly storing identical outputs.
  Carry the rank separately in reverse so each gradient has one owner.
  The strided cases use GPU event timing because the operator allocates
  device shape metadata from Python. The oracle shifts the argument
  by 20 before applying the digamma recurrence with CPU FP64 autograd
  to avoid truncation in the native small-argument trigamma series.
* Polygamma orders zero and one each have fixed, tuned and pointwise
  primals. Save only the forward tuning metadata and use the original
  backward input. The pointwise cases include the input packing launch.
  Use the original portable division for trigamma. For higher orders
  the same zeta expansion uses reciprocal integer powers by squaring
  in reverse. A double accumulator where available avoids overflow
  before scaling. The ordinary zeta forward still calls libdevice.
* On half inputs six wide-domain tests initially failed near overflow.
  The original kernel rounds the derivative to the operand dtype
  before applying the cotangent. A weight of 0.75 could mask an
  overflow when rounding only at the end. FP16 and BF16 now generate
  the diagonal using VTC with a unit cotangent and apply the user's
  weight with FlagGems mul. Account for both stages and time only the
  full backward there. FP32 uses the actual cotangent directly.
* The combined digamma backward and psi files passed 464 tests.
  The two extra digamma forward files passed 41 quick checks. The
  full polygamma files passed 478 of 484 on the first run. After the
  rounding change all 297 backward and in-place tests passed. Both
  profiles passed all twelve runner cases. The eligible half and
  BF16 checks passed as well.

```sh
python benchmarks/flaggems/digamma_probe.py ref
python benchmarks/flaggems/digamma_probe.py vtc
python run-benchmark.py flaggems --op digamma psi psi_double psi_strided psi_strided_double --check-only
python run-benchmark.py flaggems --op poly_digamma_small poly_digamma poly_digamma_strided poly_trigamma_small poly_trigamma poly_trigamma_strided poly_zeta --check-only
(cd flaggems-vtc && PYTHONPATH=src python -m pytest -q tests/test_{digamma_backward,special_psi,polygamma,polygamma_backward,polygamma_backward_}.py)
(cd flaggems-vtc && PYTHONPATH=src python -m pytest -q --quick tests/test_{digamma,special_digamma}.py)
```

## Inverse error function and normal quantiles

* Pair the independent explicit erfinv backward with the polynomial
  special overload. The original special overload had no autograd
  bridge. Keep the input and differentiate its actual polynomial.
  Express the infinite endpoints and invalid values with the primal
  log singularity and return the packed logical order for transposes.
  The distinct libdevice overload is blocked. Both FP32 profiles and
  both low-precision tails passed. The two upstream files including
  fork tests passed 85 cases.
* `special_ndtri_vtc` accepts only FP32. It keeps the input **instead
  of** the normal quantile. There is no extra saved tensor. The
  existing output-only and higher-order interface remains independent.
  Both the flat and strided first-order entries passed both profiles
  and all 44 upstream and added tests, including probabilities as small
  as 1e-38. The reversing grid assigns one program per tile. This
  replaces a grid-stride loop whose tape bound could not be proven.
  Use the signed log singularity at zero and one to keep the
  divergent slope. The original double path calls __nv_normcdfinv,
  which has no reverse rule. No FP64 coverage is claimed here.
* The standalone probe below isolates these limitations and the
  unsupported external calls from I1, psi and polygamma. The loop
  fails with the tape-length diagnostic, the single-tile version
  passes. External calls fail with the named missing reverse rule.
  Native AD support would avoid the portable specializations.

```sh
python run-benchmark.py flaggems --op special_erfinv ndtri ndtri_strided --check-only
(cd flaggems-vtc && PYTHONPATH=src python -m pytest -q tests/test_{special_erfinv,erfinv_backward,special_ndtri,special_ndtri_backward}.py)
python benchmarks/flaggems/special_probe.py all
# Or pass grid, tile, ndtri, inv, tan, tan64, div, fast_div, pow or exp.
```

## Floating remainders and zero semantics

* The FP32 pair of stored numbers 0.7 and 0.1 has a quotient just
  under seven. The original CUDA % gives −2.2352e−8, whereas FP64
  on those same operands rounds the remainder to about 0.1. The
  handwritten and generated divisor partials both give −6. Keep
  the discrepancy visible in the separate boundary probe. Pair
  the timeable cases on exactly representable boundaries. The fork
  uses FlagGems fmod for floating inputs and preserves the input
  when its magnitude is smaller than the divisor. The latter also
  avoids losing subnormal dividends. Integer remainder is unchanged.
* The VTC specialization uses the equivalent floor reduction form
  with the **existing** corrected FlagGems floor divider. This avoids
  the illegal math.copysign operation generated from differentiating
  floating %. Check both inputs, each alone, stride and broadcast
  cases, signed zeros, 0.7 / 0.1 and the FP64 floor boundary. The
  profiler test requires one generated derivative. The two scalar
  rows compare a selected output of the frozen fused tensor VJP with
  a passive scalar. They are diagnostic full backwards. The original
  scalar-divisor API simply returns its cotangent on the host and
  ATen lacks the scalar-dividend autograd overload.
* Tensor fmod has a different quotient convention. Its original VJP
  computes one partial and passes the dividend cotangent through.
  The portable reverse primal truncates the quotient toward zero,
  retaining the opmath and storage conversion. The ordinary forward
  keeps libdevice, whose fmodf has no reverse rule. The separate
  scalar-divisor identity has no handwritten Triton derivative.
  Across both remainder files, fmod and fmod backward, the full
  rerun passed 1,755 tests with 573 skips.
* The standalone probe below isolates a lowering gap for % and a
  missing external rule for fmodf. The two portable reductions pass.

```sh
python benchmarks/flaggems/remainder_probe.py ref
python benchmarks/flaggems/remainder_probe.py vtc
python benchmarks/flaggems/mod_probe.py all
python run-benchmark.py flaggems --op remainder remainder_ts remainder_st fmod --check-only
(cd flaggems-vtc && PYTHONPATH=src python -m pytest -q tests/test_{remainder,remainder_nonfinite,fmod,fmod_backward}.py)
```

## Logarithmic products and standalone randomized ReLU

* Xlogy and the independent special overload each replace **two**
  handwritten operand launches. The scalar variants instead isolate
  just the matching handwritten partial with a passive rank-zero
  tensor. The product remains active at zero x and positive y.
  Outside that regular domain, zero weight suppresses the x partial
  except where y is NaN. A zero over zero in the y partial must still
  propagate NaN. A global strong-zero option cannot do both. The
  generated specialization selects a passive alias of x on inactive
  lanes, using the existing seed read-only. No additional allocation
  or saved value is needed for these aliases. A mask handles zero x
  and nonpositive y. At zero x and infinite y the ordinary forward
  returns zero while the pullback retains the product's infinite
  slope. Mixed dtypes keep separate original gradient types.
* An antisymmetric broadcast exposed a 3.815e−6 residual in a sum
  expected to be zero. For FP32 operands use a double partial
  accumulator on devices with FP64 before casting back. This is
  outside the equal-shape timing cases. The upstream xlogy, backward
  and special files passed 1,826 cases with 72 skips. After adding
  the special entry the rerun of its tests with xlogy backward and
  the in-place alias passed all 185 checks.
* The standalone RReLU operator has two definitions distinct from
  the noise-returning family. Both use the sloped branch at zero to
  match the explicit backward. The public training node keeps only
  the primal operands including its input draws. For a single-kernel
  comparison supply identical raw draws. Prepare the frozen API's
  effective slopes before timing and include both in the input
  fingerprint. The full standalone file passed 38 tests.
* A six-case seven-replay smoke on the shared device verified the
  timing path, including strided double psi without graph capture.
  Treat the timings as diagnostics only. Double strided psi used
  255 registers and reported 194 spills. The zeta pullback used 224
  registers and showed high latency. Inspect register pressure,
  loop scheduling and repeated wide powers in a dedicated run.

```sh
python run-benchmark.py flaggems --op xlogy xlogy_ts xlogy_st special_xlogy rrelu_plain rrelu_draws --check-only
(cd flaggems-vtc && PYTHONPATH=src python -m pytest -q tests/test_{xlogy,xlogy_,xlogy_backward,special_xlogy,rrelu}.py)
python run-benchmark.py flaggems --op poly_digamma poly_zeta psi_strided_double ndtri_strided digamma special_erfinv --replays 7
```

## COO masks and sparse softmax

* The two value gathers differentiate the original payload loads. Repeated
  destinations accumulate in a fresh shadow. Sparse lookup uses the existing
  hit vector (including misses) so its binary search is unnecessary in
  reverse. The runner supplies fixed coalesced keys and checks exact hit
  positions. Scalar, vector and lookup comparisons passed FP32 tail and
  dense and both low-precision tail profiles. The full mask files passed
  559 tests.
* The frozen dense gather decodes the first dense axis fastest. On a
  two-by-three payload the first row is `[6,9,7]` instead of `[6,7,8]`
  and a ramp cotangent gives a peak gradient error of 2. The fork decodes
  the last axis first and packs noncontiguous indices. The probe agrees
  exactly with indexed PyTorch autograd. Restrict comparisons with the
  frozen gather to zero or one dense axis.
* `spmask_probe.py dynamic` reproduces a loop tape allocation error
  (`Triton tape exceeds the scratch offset range`). Specializing the
  known width in reverse succeeds. This is a loop bound issue. The
  input is linear so reverse needs no saved values.
* Dense softmax differentiates a single primal with its saved result.
  The reference calls the same backward twice with distinct write modes.
  A sentinel-filled check shows that the upstream launch for a
  `(3,5,131)` value buffer on axis one omits columns 128 through 130.
  The fork adds a grid dimension for the remaining tiles, specializes
  the chunk count and tests wide and long axes in FP32 and FP64. The
  compared configurations fit the original grid.
* For contiguous runs the coarse length profile is only a lower bound.
  Bound the reverse loop with the coalesced extent, give non-heads zero
  iterations and reconstruct the intermediate exponentials overwritten
  by normalization. The fork uses the existing saved output. Tests cover
  mixed lengths up to 137 and singletons. The separate all-singleton
  kernel is a degenerate case with an exactly zero VJP for finite data.
* `early_return_probe.py saved` isolates alternative stores and a nested
  return before a loop. VTC reports `saved-output-args requires known
  pointer accesses`. With `combined` the MLIR reader rejects an
  unregistered dialect. The one-exit version (`mask`) passes. Investigate
  control flow lowering and saved-output access analysis before tuning.
* In the two scatter paths the maximum is a passive shift. Neither max
  kernel is credited as differentiated. Reverse replays the maximum and
  exponential reduction, differentiates the in-place normalization with
  a private shadow, then passes **both** cotangents to the scatter VJP.
  No extra forward buffers survive. The normalization stages were tested
  separately in [b03b5f84e](https://github.com/vimarsh6739/FlagGems/commit/b03b5f84e)
  and [d1ae3dbc8](https://github.com/vimarsh6739/FlagGems/commit/d1ae3dbc8).
  These are multi-launch comparisons. Account for the full replay cost.
  The scalar paths explicitly cast exponentials through FP32 upstream,
  so FP64 comparisons cover the dense and vector payload paths.
* The separate negative sparse-axis rule uses an entry-local surrogate
  in upstream. This contract is retained separately and excluded from
  group softmax comparisons. Both shape profiles passed for all seven
  softmax cases. The full softmax files reported 1,302 passed and one
  skipped. A seven-replay smoke covered all ten new cases.

```sh
python run-benchmark.py flaggems --op sparse_mask sparse_mask_payload sparse_lookup --check-only
python run-benchmark.py flaggems --op sparse_softmax_dense sparse_softmax_dense_double sparse_softmax_runs sparse_softmax_singletons sparse_softmax_scatter sparse_softmax_payload sparse_softmax_payload_double --check-only
python run-benchmark.py flaggems --op sparse_lookup sparse_softmax_runs sparse_softmax_payload --replays 7
(cd flaggems-vtc && PYTHONPATH=src python -m pytest -q tests/test_{sparse_mask,sparse_mask_backward,_sparse_softmax,_sparse_softmax_backward_data}.py)
for arm in ref vtc; do
  python benchmarks/flaggems/smask_layout.py "$arm"
  python benchmarks/flaggems/sparse_axis_probe.py "$arm"
done
python benchmarks/flaggems/spmask_probe.py static
python benchmarks/flaggems/spmask_probe.py dynamic
python benchmarks/flaggems/early_return_probe.py mask
python benchmarks/flaggems/early_return_probe.py saved
python benchmarks/flaggems/early_return_probe.py combined
```

## Sparse log-softmax

Three differentiated kernels cover contiguous vectors, middle-axis
payloads and pooled coordinates. Nine cases include both FP32 and FP64,
short butterflies, longer ordered loops, sparse rank nine and segmented
groups with unequal lengths. Six are direct single-launch comparisons.
The pooled reference performs a sum and a separate write. The runner
starts with aligned cotangents on both sides and checks the grouping
permutation. Both profiles passed. The full forward and backward-data
files reported 601 passes, including mismatched sparse supports.

The autograd node retains only the original log probabilities. Within
each group these equal the original logits minus one scalar. Since the
function is invariant to a constant shift, its Jacobian at the saved
point is the same. Use this buffer as the VTC input in combined reverse.
Using it *also* as a saved output would violate the storage-disjointness
requirement. The maximum is a passive stabilizer. The separate standalone
backward-data function accepts arbitrary supplied output values and
retains its own contract. The autograd path has no handwritten fallback.

* The frozen support join covers only the first 1,024 values per COO
  entry. On a `(3,513)` payload the error against dense autograd peaks
  at 3.70. The tiled join gives 2.38e-7 on the same input. The frozen
  128-lane butterfly attempts a 64-lane reshape for lengths 65 through
  128. The fork adds the missing first pairwise stage. The probe tests
  length 65 and the public tests also include both endpoints.
* Dev32 lacks reverse rules for external `__nv_expf`, `__nv_exp` and
  `tt.split`. Standalone probes exercise the failures. Use `tl.exp` in
  reverse, keep libdevice in the public forward and express each butterfly
  stage as a reduction of exactly two values in the original pairing.
  Bound serial loops by the dense reduction length or the smaller of
  the coalesced row count and the sparse extent. Large sparse bounds can
  still inflate scratch allocation. Inspect the reverse loop schedule.

```sh
python run-benchmark.py flaggems --op sparse_log_wide sparse_log_wide_double sparse_log_wide_outer sparse_log_dense sparse_log_dense_double sparse_log_ordered sparse_log_pool sparse_log_pool_double sparse_log_pool_rank9 --check-only
(cd flaggems-vtc && PYTHONPATH=src python -m pytest -q tests/test__sparse_log_softmax{,_backward_data}.py)
python benchmarks/flaggems/sparse_log_probe.py ref
python benchmarks/flaggems/sparse_log_probe.py vtc
python benchmarks/flaggems/exp_probe.py intrinsic
python benchmarks/flaggems/exp_probe.py intrinsic --double
python benchmarks/flaggems/exp_probe.py external
python benchmarks/flaggems/exp_probe.py external --double
python benchmarks/flaggems/reduction_probes.py split
```

## Sparse sums

* The two direct comparisons reduce stored entries and sum a middle
  payload axis. Both differentiate real value storage with fixed sparse
  coordinates. One writes disjoint rows. The other accumulates with
  atomic adds into zero-initialized storage and needs a private shadow.
  An unbounded payload loop produces the same scratch offset failure as
  the COO gather above. Specializing the exact width in reverse resolves it.
* The scalar sum differentiates the final and partial reductions in
  reverse order. Both maps are linear so no partials are saved or
  recomputed. The [first stage](https://github.com/vimarsh6739/FlagGems/commit/8e6bf2e42)
  is also tested with independent per-tile cotangents.
* Projection differentiates accumulation into the kept sparse coordinate
  and [emission](https://github.com/vimarsh6739/FlagGems/commit/45dff0afc)
  into the compacted output. The same coordinate-to-row map is supplied
  to the frozen gather and to the value store in reverse. The second
  reverse grid dimension covers payload columns without unrolling a
  large static payload. The two count and prefix-scan kernels operate on
  passive presence flags. The comparison fixes the support, including
  gaps in the tail case, and checks the exact emitted coordinates.
  Each measured projection fits a single key block with base zero.
  The separate emission test covers two blocks. The accumulator still
  scales with the kept coordinate domain times payload width.
* The real floating-point derivative uses the VTC path for reductions.
  Identity copies and the separate non-real and FP8 backward-data
  contracts remain outside these comparisons. Test reports include
  hybrid, uncoalesced, strided and mixed-axis inputs. All 1,564 tests
  passed across both sparse sum files. Both profiles passed eight
  comparisons, four in each of FP32 and FP64. The single-launch cases
  exclude shape-table construction. The two-stage cases include both
  generated launches against one manual launch.

```sh
python run-benchmark.py flaggems --op sparse_sum_rows sparse_sum_dense sparse_sum_full sparse_sum_project --check-only
python run-benchmark.py flaggems --op sparse_sum_rows_double sparse_sum_dense_double sparse_sum_full_double sparse_sum_project_double --config dense --check-only
(cd flaggems-vtc && PYTHONPATH=src python -m pytest -q tests/test__sparse_sum_backward.py tests/test_sparse_sum.py)
```

## Regularized incomplete gamma

* Both kernels expose a generated autograd entry on finite positive
  inputs, with `a` passive and `x` active. The explicit entries avoid
  changing the separate endpoint convention of the original backward
  primitives, which clamp zero to a positive floor. There is no fallback
  in the VTC entries. The lower approximation computes in FP32. Test
  the common positive domain and both original branches. The lower
  kernel also passed FP16 and BF16 tails. The upper comparison covers
  the additional large-shape expansion and equality at `x == a`.
  The four upstream files reported 230 passes and three skips in
  quick mode, including dedicated VTC tests.
* `igamma` has a continued fraction loop inside a block-uniform skip.
  Dev32 rejects its tape across `scf.yield`. Reverse evaluates both
  branches with the original lane selection. Strong zero prevents
  invalid intermediates in inactive terms from contributing NaNs.
  Examples include `a=2, x=1` and `a=4.125, x=1000`.
* `igammac` hits the unsupported external `__nv_log1pf` on the
  asymptotic path. In reverse, factor the square of sigma out of the
  original 31-term expansion before taking the signed square root.
  This gives a smooth expression even at equality. The bound on the
  active region is below 0.32 in absolute sigma. Reuse the forward
  autotuner's selected launch. The tail chose 256 elements, four warps
  and two stages for both directions on this machine.
* The FP64 primal and VJP have different best references. At `a=x=32`
  CPU PyTorch misses the 70-digit regularized upper integral by
  3.27e-10 while FlagGems and SciPy agree within 6e-17. Use SciPy
  for the primal and PyTorch autograd for derivatives. At
  `a=0.125, x=0.2` with seed −1.5 the frozen FP64 VJP misses numerical
  differentiation by 1.77e-8, while VTC and PyTorch are within 2e-16.
  Inspect the reflected Lanczos calculation and constant precision.
  On 613 values the frozen relative L2 error was 2.52e-9 in the gradient,
  above the 1e-11 limit. Both VTC FP64 profiles passed. Keep FP64 in
  the diagnostic, outside the headline comparisons and timing ratios.
* Inspect reverse scratch and spills before future tuning. In one
  FP32 tail run the lower and upper launches reported 737,520 and
  230,400 scratch bytes respectively. The upper FP64 tail used
  255 registers, 92 spills and 460,800 scratch bytes. These figures
  depend on specialization and selected launch parameters.

```sh
python run-benchmark.py flaggems --op igamma igammac --check-only
python run-benchmark.py flaggems --op igamma --dtype bf16 --check-only
(cd flaggems-vtc && PYTHONPATH=src python -m pytest --quick -q tests/test_igamma{,c,_backward,c_backward}.py)
python benchmarks/flaggems/igammac_precision.py ref
python benchmarks/flaggems/igammac_precision.py vtc
python benchmarks/flaggems/conditional_probe.py branch
python benchmarks/flaggems/reproduce.py log1p
```

## Compressed-row reductions

* The 12 comparisons differentiate one source definition. Isolate either
  the stored values or the dense right argument for a single backward on
  each side. For joint sum and mean, compare both handwritten launches
  against one generated reverse. The indexed extrema already compute
  both gradients in a single launch.
* Use the supplied first-winner indices for the indexed backward, including
  ties, and the nnz sentinel for empty rows. The original public forward
  returns an empty index tensor. Like callers of the original standalone
  backward, the benchmark supplies the required indices separately.
  Here they are constructed and checked outside measurement with FP64
  products exact in the working precision. No new saved tensor is required
  by the fork. Accumulate half and bfloat16 contributions in float.
* The first reverse failed to lower a dynamic tape allocation for
  `crow[row + 1] - crow[row]`. The same failure occurs in the standalone
  ragged product below. Bound this trip count by the smaller of nnz and
  the column count, as guaranteed by the compressed-row invariants.
  The unmodified forward path is retained. For future work, inspect
  storage in the reverse loop. The FP32 joint sum reported 23,744 scratch
  bytes vs 192 for the weight alone, and FP64 joint mean reported 47,296.
* All 12 cases passed on both profiles. The two upstream test files
  reported 360 passes and 44 skips. In a nine-case timing smoke the
  profiler returned 13 events for seven two-kernel replays of igammac.
  The runner rejected the sample. An isolated retest captured the full
  sequence. No ratio from the incomplete capture was used.

```sh
python run-benchmark.py flaggems --op csr_sum csr_sum_values csr_sum_weight csr_mean csr_mean_values csr_mean_weight csr_amax csr_amin csr_amax_values csr_amin_weight csr_mean_double csr_amax_double --check-only
python run-benchmark.py flaggems --op csr_sum_weight csr_mean csr_amax --replays 7
(cd flaggems-vtc && PYTHONPATH=src python -m pytest -q tests/test_sparse_mm_reduce_impl{,_backward}.py)
python benchmarks/flaggems/segment_probe.py unbounded
python benchmarks/flaggems/segment_probe.py bounded
```

## Sparse addmm

* Ten FP32 comparisons cover a single CSR primal. Bias-only tests
  exercise full, scalar, vector, row and column broadcasts. For the sixth
  one-to-one test the same matrix is available in CSR for the forward
  and in CSC for the handwritten weight gradient. Both preparations take
  place outside measurement. The CSR-only variant includes the three
  transpose launches as well as SpMM. The stored-values cases include
  dense multiplication and sampling on the original side. For CSC include
  the generated side's permutation back to caller order. Joint backward
  includes seven handwritten launches.
* Bound only the reverse specialization's CSR loop. Omit arguments behind
  inactive branches on empty support, where a null pointer would prevent
  VTC's disjoint storage proof. Preserve zero scalar behavior, gradient
  activity, original layouts and opmath accumulation. CSC conversion is
  a coordinate lookup on sorted rows. The test suite includes an empty
  pattern and aliased upstream gradient, repeated pullbacks, strided
  weights, and all three sparse layouts.
* Both profiles passed on both sides. The full upstream files with
  regressions reported 1,936 passes and three skips. Four seven-replay
  timing smokes passed. The FP64 diagnostic stays separate. The handwritten
  SpMM explicitly casts both operands to float and accumulates there,
  yielding relative L2 errors 4.49e-8 and 6.08e-8 for the weight gradient.
  The generated path was within 1.1e-16 against FP64 dense autograd.

```sh
python run-benchmark.py flaggems --op sparse_addmm_full sparse_addmm_vector sparse_addmm_scalar sparse_addmm_row sparse_addmm_col sparse_addmm_weight_csc sparse_addmm_weight sparse_addmm_values sparse_addmm_values_csc sparse_addmm_joint --check-only
python run-benchmark.py flaggems --op sparse_addmm_full sparse_addmm_weight_csc sparse_addmm_joint sparse_addmm_values_csc --replays 7
python benchmarks/flaggems/precision_issues.py --op sparse_addmm_weight --dtype fp64
(cd flaggems-vtc && PYTHONPATH=src python -m pytest -q tests/test_sparse_addmm{,_backward}.py)
```

## Sampled addmm

* For fixed CSR support, dense cotangents have distinct semantics for
  the input and the two factors. ATen applies the structural mask to the
  product only. The additive input receives a dense gradient even where
  it has no stored value. Express this as a dense-output specialization
  of the original primal, separating the additive point and the
  write-only output. The original in-place sparse forward is unchanged.
  Use a zero additive point since the expression is affine in this argument.
  Reconstruct the index map from the CSR structure inside the pullback.
  An incoming CSR gradient can have different support. Return its indices
  and pack the generated values in that order. Reduce broadcast batches
  with the original FlagGems sum.
* The additive-only comparisons isolate one reverse vs one multiplication.
  The product comparisons include the index-map launch on the generated
  side and the original masking, scaling and batched matrix multiplies
  on the handwritten side. The reference uses dense FP64 autograd and
  a fixed Boolean mask, including a structurally present zero.
* Launch constraint observed with `sampled_addmm_joint_double --config dense`.
  A 64 × 64 × 32 FP64 reverse tile required 114,688 bytes of shared memory
  against 101,376 available on this machine. The 32 × 32 × 32 reverse uses
  49,152 bytes with no reported spills. The new 64-column regression guards
  this change. Future scheduling work can inspect the live ranges of the
  two dot pullbacks. No changes to the forward policy.
* Upstream forward and backward files with regressions reported 2,056 and
  33 passes respectively. FP32 and FP64, both shapes, and the bias-only
  and joint FP32 timing paths were exercised.

```sh
python run-benchmark.py flaggems --op sampled_addmm_bias sampled_addmm_left sampled_addmm_right sampled_addmm_joint sampled_addmm_bias_double sampled_addmm_joint_double --check-only
python run-benchmark.py flaggems --op sampled_addmm_joint_double --config dense --check-only
python run-benchmark.py flaggems --op sampled_addmm_bias sampled_addmm_joint --replays 7
(cd flaggems-vtc && PYTHONPATH=src python -m pytest -q tests/test_sparse_sampled_addmm{,_backward}.py)
```

## Special-function aliases, Euclidean distance and alternative scans

* The special log1p, I0, sinc and logit paths have distinct definitions
  from the ordinary names. Use the original tensor kernels and their
  ordinary handwritten counterparts. The I0 polynomial requires strong
  zero for the unused singular expression. Log1p still computes the log
  of a float sum. Sinc uses the even Taylor polynomial for phase magnitude
  below 0.25 and guards the unused denominator. Logit uses strict clamp
  comparisons, separate logs, and an explicit invalid real branch to keep
  out-of-domain tangents NaN. Layout copies align the flat logit kernel
  with the logical traversal. The four files reported 1,279 passes and
  48 skips before the final unclamped-domain regression. The updated
  logit file passed all 68 tests.
* For special log-softmax, keep the short-row launch and the online
  autotuner. Record the latter's selected parameters, specialize the
  reduction width and reuse the actual log probabilities. A 3 × 5 × 7
  contiguous input with dim 1 shows a reference address bug. The original
  short path takes 21 programs and a stride of 35. Program 3 starts at
  105, past the 105-element allocation. The replacement decodes the outer
  and inner coordinates separately. Do not launch this case in the frozen
  checkout. The paired short case uses the last axis. The online kernel
  already addresses interior axes correctly. All 13 tests passed, including
  the new interior-axis regression and rows of width 8,192.
* The standalone Euclidean backward reconstructs a padded matrix product
  to match native behavior. At [10000,10000] and [10000,10001] this
  rounds to zero, while the FlagGems direct difference and a CPU FP64 norm
  both yield one. The standalone and native gradients are zero. VTC yields
  [0,−1] and [0,1] at unit seed, exactly matching FP64. Preserve the
  standalone native API and connect autograd of the direct primal to
  VTC, including coincident-point handling and batch reductions. Compare
  two handwritten launches with one combined reverse. All 24 tests passed.
  Both profiles passed for every pair in this section. Four timing smoke
  cases also passed.
* The alternative `_logcumsumexp` entry exposes three more blocked real
  definitions. The short row and chunk stages both reject the custom scan
  combiner. The in-place carry uses device log1p, which has no reverse
  rule. All three probes validate the primal before invoking VTC. The
  complex variants require a different comparator since the handwritten
  path in `logcumsumexp.py` accepts only real inputs.

```sh
python run-benchmark.py flaggems --op special_i0 special_logit special_log1p special_sinc special_log_softmax_small special_log_softmax_large special_log_softmax_chunked special_log_softmax_interior euclidean_dist euclidean_dist_wide --check-only
python run-benchmark.py flaggems --op special_logit special_log_softmax_small special_log_softmax_large euclidean_dist --replays 7
(cd flaggems-vtc && PYTHONPATH=src python -m pytest -q tests/test_special_{log1p,i0,logit,sinc,log_softmax}.py tests/test_euclidean_dist{,_backward}.py)
python benchmarks/flaggems/distance_probe.py ref
python benchmarks/flaggems/distance_probe.py vtc
for part in row tile carry scan log1p; do python benchmarks/flaggems/scan_probes.py "$part"; done
```

## Slow and dilated convolutions

* Three NCHW forward definitions select the 1×1 dot, general implicit
  dot and FP64 scalar paths. Retain the original channel loop. Pass the
  inverse permutation of a dense filter as a view to the strided reverse
  and return the weight-layout shadow. Inactive bias no longer aliases
  the input in the reverse launch. Both arguments are available in
  autograd. The separate ATen output-mask schema lacks a bias value,
  so use a zero point for that affine argument. Validate overwrites and
  out buffers as well as repeated pullbacks on noncontiguous inputs.
* The 16 profiles separate raw one-argument activities, split weight
  reductions and joint results. The frozen FP32 bias-only program takes
  both two-stage reduction branches (lines 1156 and 1362 of
  `_slow_conv2d_backward.py`). Count the entire four-launch sequence.
  The FP64 standalone mask and autograd programs have different kernels,
  so each has its own comparison. All 130 tests passed.
* The joint dot initially reported that the tape exceeds the scratch
  offset range, or has no provable constant upper bound. The standalone
  example uses an unused argument aliasing the left matrix. Its input-only
  reverse works and the joint reverse fails. Making the loop static or
  removing the alias both work. Keep the latter fix. The second example
  gathers channels and filter taps. Its dynamic joint reverse still fails
  with disjoint arguments. Specialize the flattened contraction width in
  the dilated 2D kernel and the filter and channel sizes in 3D. Future
  work could improve read-only alias analysis and replay of indexed loads.
* Dilated 2D has three forward definitions. Its handwritten backward
  combines transposed convolution, im2col and native batched matmul.
  Use full backward timing with a single batch. On two batches the
  frozen reshape tries to fit 48 results into a 24-element filter.
  The fork accumulates both batches correctly. The two files passed
  236 forward and 39 backward tests.
* For 3D the frozen filter gradient permutes the three axes. With unit
  stride and padding and dilation (1,2,3), the largest filter error is
  69.15 vs the requested FP64 geometry but only 6.1e-6 vs (3,1,2).
  The generated pullback agrees with the requested geometry to 1.3e-5
  absolute on this diagnostic. The paired runner uses equal parameters
  along all three axes. The standalone diagnostic retains the asymmetric
  case. At 64 channels and filter size 3³ the original FP64 forward also
  exceeded the device's shared memory limit (122,880 vs 101,376 bytes),
  with and without bias. Both failed tests reproduced in the frozen tree.
  Use one load stage for wide FP64 tiles in the fork. All 86 tests passed.
* Both shapes passed on both sides for all 20 profiles. Timing of
  multi-launch paths covers the whole operation including zeroing,
  layout conversion and native device work.

```sh
python run-benchmark.py flaggems --op slow_conv_1x1_{input,weight,bias,joint} slow_conv_dot_{input,weight,bias,joint} slow_conv_fma_{input,weight,bias,joint}_double slow_conv_fma_mask_{input,weight,bias,joint}_double dilated2d_1x1 dilated2d_taps dilated2d_double dilated3d --check-only
python run-benchmark.py flaggems --op slow_conv_1x1_input slow_conv_dot_joint slow_conv_fma_weight_double slow_conv_fma_mask_bias_double dilated2d_taps dilated3d --replays 7
(cd flaggems-vtc && PYTHONPATH=src python -m pytest -q tests/test_slow_conv2d_{forward,backward}.py tests/test_slow_conv_dilated{2,3}d{,_backward}.py)
(cd flaggems-ref && PYTHONPATH=src python -m pytest -q tests/test_slow_conv_dilated3d.py -k shape5)
for mode in input joint static disjoint gather gather_static; do python benchmarks/flaggems/conv_probe.py "$mode"; done
python benchmarks/flaggems/convolution_issues.py ref
python benchmarks/flaggems/convolution_issues.py vtc
```

### Slow transposed convolution and NNPACK

* In slow transpose 2D, specialize the scalar loop's input channel count
  to bound reverse storage. The FP32 joint dot reverse needed 163,840
  bytes of shared memory with the forward's 256 × 32 tile on an RTX 5090
  (limit 101,376). Cap only the reverse tile at 64 × 32. This is a
  scheduling constraint worth revisiting centrally. Test the uncapped
  launch by removing the two tile caps in `slow_conv_transpose2d._forward`
  and running `sct2d_dot_joint`. No extra tape is passed.
* The frozen autograd node computes both operand gradients, while the
  separate standalone API sums filter contributions twice for batch > 1.
  At batch two the standalone result has max error 10.89 versus FP64
  and 2.2e-6 versus twice FP64. The generated standalone result has
  2.5e-6 or smaller error against FP64 in the diagnostic run.
  All 45 transposed-convolution tests passed in the fork.
* NNPACK uses the original FP32 Neumaier compensation when enabled and
  still transfers CPU inputs and outputs. Specialize the channel loop.
  The frozen output grid omits channels after the first 32 and its
  autograd guard omits a bias-only request. Poisoning uninitialized
  storage reveals three unwritten channels at OC=35. Tile that axis and
  include bias in the guard. All 171 NNPACK tests passed.
* Both families use their real autograd nodes for the joint 3-to-1
  comparisons. To compare individual activities, the reference worker
  directly invokes the specified frozen launch with its original grid
  and arguments. This avoids charging unrelated unconditional gradients.
  All 16 comparisons passed on both configurations. NNPACK pairs stay
  within 32 channels. Run the independent diagnostics for the other cases.

```bash
python run-benchmark.py flaggems --op sct2d_{dot,fma}_{input,weight,bias,joint} sct2d_fma_{input,weight,bias,joint}_double nnpack_{input,weight,bias,joint} --check-only
python run-benchmark.py flaggems --op sct2d_dot_input sct2d_dot_joint sct2d_fma_bias_double nnpack_weight nnpack_joint --replays 7
(cd flaggems-vtc && PYTHONPATH=src python -m pytest -q tests/test_slow_conv_transpose2d{,_backward}.py tests/test_nnpack_spatial_convolution.py)
for arm in ref vtc; do python benchmarks/flaggems/convolution_issues.py "$arm"; done
```

### Depthwise 3D and overrideable convolution

* Depthwise 3D preserves the public backward helper, including calls
  through ATen. Autograd keeps the selected forward configuration.
  Standalone calls use a 256-element tile and four warps. A second grid
  dimension handles the capped-grid case. Empty inputs return initialized
  shadows. The public forward retains its FP32 accumulation. Use double
  accumulation for double VJPs to preserve the standalone precision
  requirement. The 72 forward and 138 backward tests passed.
* The original grad-input path uses one autotuned gather. Each parameter
  reduction has two stages. The reference worker calls the relevant
  frozen path for a single activity, or the complete backward for all
  five launches. FP16 and BF16 checks also verify four input/seed casts
  and one output cast per active gradient on the generated side.
* **Numerical scheduling opportunity.** In the large-window upstream test
  an FP32 shared gradient stopped at 16,777,216 when the expected count
  was 33,554,432. `atomic_precision.py` reproduces this on a two-channel
  repeat without FlagGems. FP32 and FP64 both count 524,288 correctly.
  At 2²⁵ FP32 saturates at 2²⁴ while FP64 is exact. Reverse scatter
  additions of one no longer change a float at that magnitude. Promote
  long depthwise reductions to double at this boundary. A compiler-side
  hierarchical reduction would avoid relying on long scalar atomic
  chains. This reproduces with a successful VTC
  compilation.
* The two overrideable backward APIs share the im2col pullback. One
  returns just the input gradient for ordinary 1D/2D convolution. The
  other exposes the three-bit output mask for 2D, including the out
  variant. Explicit masked zero loads use only real channels in reverse,
  avoiding materialized per-group padding. Standalone calls lack a prior
  selection and use an existing legal tile. The forward tuner is unchanged.
  Transpose and 3D routes use other primals. All 471 upstream and added
  tests passed across the three files. The single bias case uses a unit
  batch, while the joint case also charges the frozen layout copy.

```bash
python run-benchmark.py flaggems --op depthwise3d_{input,weight,bias,joint} override_{1d,2d}_input override_mask_{input,weight,bias,joint} --check-only
for dt in fp16 bf16; do python run-benchmark.py flaggems --op depthwise3d_{input,weight,bias,joint} --dtype "$dt" --check-only; done
(cd flaggems-vtc && PYTHONPATH=src python -m pytest -q tests/test_conv_depthwise3d{,_backward}.py tests/test_convolution_{overrideable,overrideable_backward,backward_overrideable}.py)
python benchmarks/flaggems/atomic_precision.py
```

### Generic convolution, volumetric im2col and transposed cuDNN wrapper

* All 14 generic profiles use one grouped implicit GEMM definition for
  normal and transposed 1D, 2D and 3D configurations. For small channel
  counts FlagGems can fuse three gradients into `_combined_gradients`.
  This gives a genuine one-to-one joint comparison. A wider filter can
  add a partial-sum merge, which is charged in full. The fork specializes
  filter volume and reduction length for reverse loops. Double inputs now
  use a double dot accumulator. The frozen forward rejects this dtype with
  `expected accumulator dtype fp64 for fp64 operands, got fp32`, so the
  paired cases use FP32. Reproduce the difference with
  `convolution_issues.py`.
* Generic deterministic execution uses the primal's tile-start argument,
  one ordered program at a time. One tap per reduction tile avoids
  overlapping address updates within that iteration. Only this route
  reuses shadows over multiple reverse calls and omits the zero-initialized
  promise. Benchmarks use normal execution. Check the cost of deterministic
  scatter scheduling and redundant primal output allocations centrally.
  Upstream passed 980 backward tests and 36 forward tests with three
  Ascend-specific skips. Four added strided FP32/FP64 tests passed too.
* The independent Conv3d kernel had no direct autograd node. The frozen
  overrideable input-gradient API and generic convolution masks supply
  equivalent handwritten derivatives. The fork attaches the node, reuses
  its autotuner choice, and retains the output slice for same-padding
  geometry. The input-only schema uses the same im2col kernel. The 17
  quick tests include five added strided and repeated-seed cases.
* Frozen `cudnn_convolution_transpose_backward` indexes the scalar row
  offset `(a * w_sh)[None, :]` inside `_conv_transpose2d_input_grad_kernel`.
  Triton rejects this with `too many indices for tensor of rank 0`.
  This is a reference implementation defect. The input and joint
  comparisons call the frozen generic transposed convolution backward
  with the same mask. The weight-only comparison uses the original
  autograd node. The fork specializes the tap and group-channel extents
  and keeps the requested IEEE or TF32x3 precision for the VJP. Two
  tests of implementation details now check the actual generated kernel
  and precision argument. The accuracy requirements are unchanged. All
  77 tests passed in the fork.
* All 21 comparisons passed on both shape profiles on both checkouts.

```bash
python run-benchmark.py flaggems --op convolution_{direct,transpose}_{input,weight,bias,joint} convolution_wide_{input,weight,joint} convolution_{linear,volume,devolume}_joint im2col3d_{input,weight,bias,joint} cudnn_transpose_{input,weight,joint} --check-only
(cd flaggems-vtc && PYTHONPATH=src python -m pytest -q tests/test_convolution{,_backward}.py tests/test_cudnn_convolution_transpose{,_backward}.py)
(cd flaggems-vtc && PYTHONPATH=src python -m pytest -q --quick tests/test_conv3d.py tests/test_convolution_overrideable_backward.py)
# Expected failure on the frozen checkout
(cd flaggems-ref && PYTHONPATH=src python -m pytest -q tests/test_cudnn_convolution_transpose_backward.py -k reaches_autograd)
for arm in ref vtc; do python benchmarks/flaggems/convolution_issues.py "$arm"; done
```

## Convolution dispatch and transposed convolutions

* `im2col_{input,weight,joint}` uses the original Conv2d tuner. The
  reverse loads zero in masked channel lanes, avoiding caller padding.
  Strided bias is packed for the forward's unit-stride access. The frozen
  joint autograd includes a native bias reduction. Its input-only and
  filter-only comparisons invoke the library's corresponding standalone
  schemas to avoid unrelated outputs. The FP64 joint case is separate.
* `cudnn_conv_*` compares the input-only schema. Select the original
  depthwise, pointwise GEMM, direct, or im2col primal before converting
  low-precision points for reverse accumulation. Both arms run the
  original forward autotuner. The standalone VTC derivative uses one
  legal configuration when it has no previously selected tile.
  `direct` and `split` exercise the same primal with different handwritten
  schedules. `line` and `large3d` reuse the existing im2col definitions.
* `transpose1d_*` and `transpose3d_*` preserve forward autotuning and
  add autograd for input, weight and bias. The standalone input ABI has
  no selected tile. Its derivative uses a fixed legal tile with the same
  primal. For 2D that ABI uses the general scalar kernel, an existing
  definition with no upstream public selector. `transpose2d_scalar`
  launches that primal directly in both checkouts.
* The two tiled ConvTranspose2d routes, the grouped 1×1 kernel and the
  general residue path each have their own case. `transpose2d_static`
  has four FP16 launches. The pullbacks share FP32 input shadows.
  Only the first pullback is allowed to assume zero gradients. The
  256-row forward tile required 151,552 bytes of shared memory in joint
  reverse on sm_120. The reverse partitions the same domain into
  64-row tiles. This is a scheduling constraint.
* `transpose2d_scatter` initializes a bias-free result with a constant
  and then scatters into disjoint positions. Its input derivative only
  needs the scatter. `transpose2d_holes` enables bias and differentiates
  both launches. The scatter uses an ordinary duplicated output with a
  private seed. Its stores consume exactly the overwritten positions.
  The initialization receives the remaining cotangent, accumulating
  into the same bias shadow. No manual masking or retained tape.
* `thnn_dot_*` and `thnn_fma_*_double` exercise the separate THNN
  implicit GEMM and FP64 scalar primals. Their handwritten counterpart
  is the matching mask of `_slow_conv2d_backward`. The THNN primal
  uses one pullback for the requested activities. FP16 and BF16
  gradients use FP32 accumulation and restore the input dtypes.
  The dense joint dot required 147,456 bytes of shared memory on a
  101,376-byte device. A reverse contraction tile of 32 with one stage
  suffices. The forward grid and precision policy are unchanged.

A correctness issue in the frozen `_conv_bwd_input_kernel` affects
channel groups larger than 16. Both `w_base` and `w_row` add the tile
offset. In a 17-channel transpose, channel 16 reads row 32. The
diagnostic keeps both addresses inside a 33-row allocation, zeroes
the excess rows and verifies the first 16 gradients. Row 16 is zero
in the frozen result while its FP64 norm is nonzero. The alternate
`convolution_backward` input mask passes the same oracle and serves
as comparator for `transpose2d_stride2` and `transpose2d_direct`.
The fork also checks two groups of 17 against PyTorch.

The evolving-pointer pointwise GEMM and THNN dot both failed to
differentiate with a dynamic contraction length. VTC reported
`'memref.alloc' op Triton tape exceeds the scratch offset range`.
The THNN scalar loop instead reported that it could not prove a
constant upper bound. The caller specializes just the contraction
length. Deriving bounds from operand geometry or rematerializing
the pointer arithmetic would avoid this specialization. The isolated
`evolving` and `wide` commands below reproduce the tape and shared
memory errors respectively. `evolving_static` and `narrow` pass FP64.

The fork passed the full Conv2d (122), ConvTranspose2d (41), THNN (91),
overrideable input (32) and cuDNN-compatible input backward (26) test
files. The quick cuDNN-compatible forward suite passed 57. The quick
1D/3D transpose and overrideable suite passed 61 with 52 upstream skips.
A nine-case timing smoke included all convolution families below, each
with three complete captures in both workers. The shared machine is
unsuitable for interpreting these timings as a performance result.

```bash
python run-benchmark.py flaggems --op im2col_joint im2col_joint_double cudnn_conv_gemm cudnn_conv_split thnn_dot_joint thnn_fma_joint_double --check-only
python run-benchmark.py flaggems --op transpose1d_joint transpose3d_joint transpose2d_static transpose2d_holes transpose2d_scalar --config dense --check-only
python run-benchmark.py flaggems --op depthwise3d_input depthwise3d_joint override_mask_weight override_mask_joint convolution_direct_joint convolution_wide_input convolution_wide_joint cudnn_transpose_weight im2col3d_bias --replays 7
for arm in ref vtc; do python benchmarks/flaggems/convolution_issues.py "$arm"; done
for mode in evolving evolving_static wide narrow; do python benchmarks/flaggems/conv_probe.py "$mode"; done
(cd flaggems-vtc && PYTHONPATH=src python -m pytest -q tests/test_{conv2d,conv_transpose2d,thnn_conv2d,convolution_overrideable_backward,cudnn_convolution_backward}.py)
(cd flaggems-vtc && PYTHONPATH=src python -m pytest -q --quick tests/test_{conv_transpose1d,conv_transpose3d,cudnn_convolution}.py)
```

### Fused activation and residual convolutions

The direct cuDNN-compatible path now also tests filter-only and joint
activity using the selected forward tile. The bias-free activation has a
standalone pointwise comparison at the saved output and a composed input
gradient. The biased line/image and volume kernels fuse activation before
rounding. Their masked input lanes now load zero explicitly. The scaled
residual case covers the epilogue separately and the full input gradient.
In the latter the forward overwrites the convolution and backward replays it
from its inputs. With a broadcast residual the fork reduces to its original
shape after the generated epilogue. Additional tests check the bias, filter,
residual and negative alpha.

The [standalone activation probe](rectifier_probe.py) reproduces two issues
independently of FlagGems. The default maximum routes the incoming gradient
to the first argument on a tie. This disagrees with the desired ReLU
subgradient on eight of sixteen inputs containing signed zeros. For the
non-propagating maximum the primal now selects the input only if positive.
With explicit NaN propagation the reverse fails to legalize
`math.copysign` in ConvertTritonToTritonGPU. The equivalent primal selects
zero when non-positive. This preserves the separate NaN policies. The two
explicit modes both pass. The first is a choice of primal convention and
the second is a candidate compiler lowering.

Both shape sets passed all twelve comparisons. Six timing smokes covered
the direct filter, both standalone epilogues, the composed routes and the
joint image kernel. The quick cuDNN-compatible suite passed 157 tests
and the residual suite passed 19. The added NaN checks passed separately.

```bash
python run-benchmark.py flaggems --op cudnn_conv_filter cudnn_conv_joint cudnn_relu_epilogue cudnn_relu_chain cudnn_residual_epilogue cudnn_residual_chain --check-only
python run-benchmark.py flaggems --op cudnn_relu_line_input cudnn_relu_line_joint cudnn_relu_image_input cudnn_relu_image_joint cudnn_relu_volume_input cudnn_relu_volume_joint --config dense --check-only
python benchmarks/flaggems/rectifier_probe.py
python benchmarks/flaggems/rectifier_probe.py --explicit
python benchmarks/flaggems/rectifier_probe.py --propagate  # expected legalization error
python benchmarks/flaggems/rectifier_probe.py --propagate --explicit
(cd flaggems-vtc && PYTHONPATH=src python -m pytest -q --quick tests/test_cudnn_convolution{,_backward,_relu,_add_relu}.py)
```

### Householder reflectors

Each case applies **one** reflector. The standalone case splits the primal
from the fused `_reflect` backward branch. The four others differentiate
the actual in-place left and right kernels in their small and tiled forms.
An independent FP64 CPU product builds the full matrix with an implicit one
and excludes the packed diagonal. It checks the packed vector, scalar factor
and matrix gradients. The complete backward includes the original zeroing,
private cotangent and workspace copies. Neither arm includes those in the
isolated kernel time. Longer products retain only the original three operands
between calls. They replay prefix states during backward. The input/output
shadow carries through the unchanged prefix and is never declared zero.
The other shadows start at zero only for the first reversed reflector.

The tiled kernels expose the row or column extent as a constant and clamp
the remaining extent to it so AD can bound the loop scratch. The original
FP64 accumulator explicitly downcasts to FP32. The [precision probe](reflector_precision.py)
measured forward relative L2 of 9.63e-9 left and 1.24e-8 right on the
reference, with all gradient errors below 2e-15. Accumulating in the operand
dtype lowered both primal errors below 4e-16. The tiled comparisons therefore
use FP32. The standalone and fused comparisons include FP64. The fork
passed all 107 tests in the two upstream files including activity subsets,
repeated and zero seeds, and products of three reflectors.

```bash
python run-benchmark.py flaggems --op ormqr_replay ormqr_left ormqr_right ormqr_tile_left ormqr_tile_right --check-only
python run-benchmark.py flaggems --op ormqr_replay_double ormqr_left_double ormqr_right_double --config dense --check-only
for arm in ref vtc; do python benchmarks/flaggems/reflector_precision.py "$arm"; done
(cd flaggems-vtc && PYTHONPATH=src python -m pytest -q tests/test_ormqr{,_backward}.py)
```

The three-case timing smoke also passed for `ormqr_replay`,
`ormqr_left_double` and `ormqr_tile_right` with seven replays. Inspect
scratch use and serialized updates in the generated tiled reduction in
the joint optimization pass. The tiled right call had a much larger gap
than the fused call in this shared run. Recheck on an idle device first.

### Matrix exponential

The scalar route differentiates the pointwise `exp`. Native Triton
double exponential preserves FP64 and avoids the missing reverse rule
for `__nv_exp`. For orders 2 through 16 the entire scaling, degree-18
polynomial and squaring loop form one kernel. The existing floating cap
on the number of iterations did not survive conversion to an integer in
VTC's bound analysis. Repeating the same bound after the cast fixed
`'memref.alloc' op cannot prove a constant upper bound for Triton tape length`.
The [probe](squaring_probe.py) uses just two squarings. Kernel metadata
still shows 4 MiB (FP32) or 8 MiB (FP64) of scratch per matrix in the
integrated pullback. The caller chunks batches at 16. Tighter bounds
or recomputation of loop states could substantially reduce scratch.
For both scalar and small cases the frozen comparator constructs a
doubled matrix, exponentiates it and extracts the upper-right block.

Above order 16 the exponent kernel selects an integer schedule. The
differentiated steps are five products, a [five-output linear combination](https://github.com/vimarsh6739/FlagGems/commit/fc28571b4ea0f5bc8df8bda41029173ad7d61ce7),
one sum and zero or more conditional squares. The node retains only the
matrix. It replays the original stages within backward with a disjoint
result for the in-place accumulator. The product and square expose the
reduction extent as static. The 65×65 FP32 case required 114,688 bytes
of shared memory for a reversed product on a device allowing 101,376.
Using one pipeline stage for 64-wide reverse products and squares resolves
that scheduling issue without changing the original forward metadata.

The isolated product and sum cases use the existing BMM and add
pullbacks on the corresponding unscaled two-input launches. For the
full chain, one matrix takes the identity branch of the square, the other
takes a product. The input scale and 0.01 cotangent multiplier keep the
doubled reference matrix in the same one-step regime. The runner verifies
all 11 handwritten launches, 9 replays and 8 generated launches. Host
exponent reads require the eager `backward_gpu` timing scope. All ten
comparisons passed in both shape sets. The fork passed 222 tests in
the combined scalar and matrix-exponential files.

```bash
python run-benchmark.py flaggems --op matrix_exp_scalar matrix_exp_small matrix_exp_product matrix_exp_sum matrix_exp_staged --replays 7
python run-benchmark.py flaggems --op matrix_exp_{scalar,small,product,sum,staged}_double --config dense --check-only
python benchmarks/flaggems/exp_probe.py external --double  # missing external adjoint
python benchmarks/flaggems/exp_probe.py intrinsic --double
python benchmarks/flaggems/squaring_probe.py  # unrecognized bound
python benchmarks/flaggems/squaring_probe.py --integer-bound
(cd flaggems-vtc && PYTHONPATH=src python -m pytest -q tests/test_{exp,linalg_matrix_exp,linalg_matrix_exp_backward}.py)
```

### Ragged embedding bags

The original weighted sum, unweighted sum, mean and maximum share one
definition. The VTC call uses one program per feature tile with a private
mapping, lengths and optional winner storage. The arbitrary-start ragged
loop produced `Triton tape exceeds the scratch offset range`. A zero-based
loop over the number of remaining indices bounded by the total count
keeps the same indexing. The backward starts at already validated inputs.
The original forward still handles malformed indices and offsets.

The new dense node supports table-only, sample-only and joint activity.
A separate sample-only case calls the original standalone API. It can
differentiate at zero samples because the weighted sum is linear in them.
With a sorted mapping and absent offsets the fork recovers boundaries
using searchsorted. The unmodified dense helper is the timing reference
for the table branch. It has neither the original table nor the offsets.
The original sparse and frequency-scaled helpers remain separate contracts.
Frequency weighting is an imposed gradient convention and sparse output
needs a different representation. No derivative in these six cases calls
either path. The auxiliary mapping, sizes and winners are compared exactly,
including the first winning row in a tie, a padded bag and an empty bag.

The checks passed FP32, FP16 and BF16 tails and dense FP32. The three
upstream files passed 694 tests with 221 skips including vendor-specific
and invalid-input coverage. Independent activity and mutation tests include
FP64. Timing smokes covered maximum, the standalone sample rule and the
two-launch comparator for joint activity. A future compiler investigation
could reduce ragged scratch by using a per-bag trip bound instead of the
global index count.

```bash
python run-benchmark.py flaggems --op embedding_bag_{sum,mean,max,weighted,sample,joint} --dtype bf16 --check-only
python run-benchmark.py flaggems --op embedding_bag_max embedding_bag_sample embedding_bag_joint --replays 7
(cd flaggems-vtc && PYTHONPATH=src python -m pytest -q tests/test_embedding_bag{,_per_sample_weights_backward,_dense_backward}.py)
```

### Tanh recurrence and packed sequences

The sequence and final hidden state both receive independent cotangents.
The CPU oracle unrolls the recurrence, retaining the tail of the state
for the packed rows that have already finished. Nine cases cover seven
definitions. The batch-first copy is isolated. The original sequence
and hidden cotangent copies in the other cases are verified setup and
remain inside total timing. The projection-only comparator executes its
actual input, weight and two-bias kernels. The packed comparisons use
either one step or three decreasing active batches. They use the original
saved pre-step states. Parameter shadows are declared zero only on the
first step. Direction contributions share the input shadow.

* Static bounds expose the sequence and reduction sizes to AD. The vector
  kernel reuses a state buffer and a read buffer across steps. In the
  [standalone probe](recurrence_probe.py) the four-warp reverse with one
  pipeline stage gave 0.126 relative L2 error in the recurrent weight.
  The one-warp control reached 7.9e-8. In FP16 with only initial state
  and weight active, the same change reduced weight error from 0.080
  to 0.00043. The symptom is consistent with an ordering problem between
  warps. A static sequence bound also made the multi-warp primal unreliable.
  The fork uses a single warp for vector recurrence, preserving the state
  buffers. A fully dropped input uses a safe denominator in the inactive
  branch to avoid zero divided by zero.
* The frozen FP32 backward leaves multiple dot precisions implicit.
  The [native reference probe](recurrence_reference.py) gives an input
  gradient error of 9.43e-4 at width 9 with TF32. The runner requests
  the public IEEE default for both workers only inside these RNN cases,
  bringing the discrepancy to 8.12e-8. Explicit forward precision is
  unchanged for these comparisons. The frozen FP16 dot backward fails
  with a mixed FP32 and FP16 product. Only the fork tests those gradients.
* On the 5090, original FP32 forward widths 67 and 128 required 182,272
  and 147,456 bytes of shared memory. The original width 67 reverse
  required 319,488. The limit is 101,376. The fork tiles K in strips of
  16 and gathers the matching recurrent state lanes, retaining the tanh
  update and using IEEE products. The ordinary small forward retains its
  full tile. The larger NVIDIA forward uses the same reduction strips
  when needed. For the paired dot case the original selector takes
  `prefer_persistent_dot=False` at a smaller width. The paired split
  case binds the two original launches directly at that width. It replays
  the projection once inside backward. The public split dispatch was also
  checked at width 128 in the fork. Vendor-only Ascend and MetaX
  specializations were outside the CUDA runs.

The full RNN file passed 39 tests with 25 backend skips. This includes
two layers, both directions, irregular strides, complete dropout, partial
activity and low precision. Both paired shapes passed and seven timing
smokes exercised layout, dense and packed calls.

```bash
python run-benchmark.py flaggems --op rnn_tanh_{vector,dot,projection,split,batch_first} --check-only
python run-benchmark.py flaggems --op rnn_tanh_packed_{vector,dot}{,_ragged} --config dense --check-only
for w in 4 1; do
  python benchmarks/flaggems/recurrence_probe.py --reuse --warps "$w"
  python benchmarks/flaggems/recurrence_probe.py --low --partial --warps "$w"
done
python benchmarks/flaggems/recurrence_reference.py ref
python benchmarks/flaggems/recurrence_reference.py ref --ieee
python benchmarks/flaggems/recurrence_reference.py ref --width 67 --ieee  # resource limit
python benchmarks/flaggems/recurrence_reference.py ref --width 67 --ieee --half  # dtype error
python benchmarks/flaggems/recurrence_reference.py vtc --width 128 --ieee
(cd flaggems-vtc && PYTHONPATH=src python -m pytest -q tests/test_rnn_tanh.py)
```

### CTC and the normalized input contract

Three likelihood recurrences in `ops/ctc_loss.py` and the cuDNN-compatible
recurrence all passed. The original ATen and cuDNN entries accept logarithms
of probabilities. Their supplied gradients already include projection
through normalization. Differentiating the recurrence on unconstrained
entries alone gives the negative alignment posterior. On a 12 × 3 × 7
input this differed from the PyTorch callback by 67% in relative L2.
Composing with log-softmax gave 2.2e-7. The comparisons start with **actual
logits** and run the original log-softmax kernel on each side. VTC
differentiates both launches. The hand side uses the projected callback
once. The independent FP64 reference in `alignments.py` builds reachable
states, sums alignment paths and uses PyTorch autograd. The fork tests
also compare with PyTorch's built-in loss.

* `ctc_loss` and `ctc_concat` use the unreduced `ctc_loss_from_logits`
  entry, padded or concatenated labels, repeated symbols and ragged lengths.
  Apply an outer reduction to the per-example losses if needed. The
  derivative of the training recurrence replays in private active in/out
  scratch. The node releases the original forward history. The two
  log-softmax buffers are the actual input and output. The standalone
  raw log-probability callback remains independent.
* `ctc_rolling` and `ctc_full` use the previously inference-only two-row
  primals. They return one loss or contribution per batch entry together
  with a seeded VJP. Compare **forward and backward together** against
  the full-history training kernel plus its two hand launches. The second
  comparison uses the contributions before the outer sum. The fork also
  tests mean scaling. These kernels overwrite their own state, so the
  VTC launch has one warp, one stage and a private zero-initialized shadow.
* `cudnn_ctc` uses prepared metadata and the original joint result
  contract. The hand computation includes ATen's per-example cotangent
  scaling. Combined reverse writes loss and consumes its own copy of the
  seed. VTC needs a bounded time loop to allocate scratch. The original
  runtime upper bound produced a Triton tape offset error. Only reverse
  supplies an optional static trip count, leaving normal forward calls
  dynamic. The saved log-softmax output feeds the second VJP.
* These comparisons cover finite alignments. The general cuDNN schema
  prescribes a zero loss yet a nonzero gradient for an empty target.
  The explicit logits entry rejects this condition. The frozen general
  callback and the original unnormalized input schema have no dispatch
  path from a VTC comparison. No replacement of those contracts is claimed.

All five pairs passed both shapes, with separate timing smoke tests for
backward and joint work. The two full test files passed 140 tests with
23 skips before the two rolling additions. The CTC quick suite then
passed 63 including the six rolling-state cases.

```bash
python run-benchmark.py flaggems --op ctc_loss ctc_concat --check-only
python run-benchmark.py flaggems --op cudnn_ctc ctc_rolling ctc_full --config dense --check-only
python run-benchmark.py flaggems --op ctc_loss cudnn_ctc --replays 7
(cd flaggems-vtc && PYTHONPATH=src python -m pytest -q tests/test_{ctc_loss,cudnn_ctc_loss}.py --ref cpu)
```

### Scaled dot-product attention

Compare the two hand launches (row-dot preparation and attention
backward) with the generated VJP of `_attn_fwd`. Grouped query attention
also reduces key and value contributions across query heads on the
frozen side. The runner times complete backward work with IEEE FP32 dot
precision on both sides. All five unmasked cases passed tail checks and
timing smokes. The original forward autotuner is retained.

The fork bounds both sequence dimensions and expresses the causal
diagonal as a fixed trip count. Advancing key, value and mask pointers
are computed from the current key index so the AD analysis can follow
the loads. The value head and batch offsets now use their own strides.
The autograd path can reuse the real output and base-two log-sum-exp
for a matching small, contiguous, unmasked launch. Other calls use
combined reverse with a bounded tile. The VJP handles passive inputs,
a broadcast bias, disjoint shadows for shared projections, and incoming
gradients with noncanonical strides. The original standalone backward
API still returns three gradients.

**Reference discrepancies.** The frozen implementation scales the
scores for base-two exponentials but adds a finite bias in the wrong
units. Its backward ignores the bias. At shape 1 × 2 × 33 × 32 with
37 keys, additive-mask output relative L2 was 0.146 and all three
gradient errors were about 0.47. Its boolean conversion negates the
allowed entries and can overflow to negative infinity. We observed
both incorrect finite results and NaNs. The fork converts bias units,
uses True for allowed entries, and gives empty rows zero weight and
a safe denominator. It applies padding after scaling. At zero and
negative scales both the frozen kernel and this installation's CPU
SDPA produced NaNs. Explicit FP64 scaling followed by masking and
softmax agreed with the fork to 4.1e-8 maximum absolute output error.
All these cases are outside the timing set. The new fork tests also
check their gradients, with no tolerance changes. Twelve legacy and
new cases passed, along with the selected mask-broadcast regressions.

**Resource limit.** At head width 48 the original FP32 backward requested
214,528 bytes of shared memory on an RTX 5090 with a 101,376-byte limit.
The generated reverse passed at FP32. Use `sdpa_wide` for the supported
FP16 pair and `sdpa_24` for a non-power-of-two FP32 pair.

**Compiler investigations.** A passive boolean load and an unrelated
saved output trigger `saved-output-args requires known pointer accesses`
without FlagGems. The same example passes in combined reverse. Inspect
the pointer cast of the boolean argument in saved-output analysis.
Fully masked rows also need strong-zero propagation. With a finite
half-precision bias and a 32 × 16 tile, four warps produced nonfinite
query/key gradients. One warp or widening the mask to FP32 before AD
avoided the failure. This is a separate precision or scheduling
investigation. The fork moves the original bias cast before the VJP
and converts an active bias gradient back to its input dtype.

```bash
python run-benchmark.py flaggems --op sdpa sdpa_gqa sdpa_causal sdpa_24 sdpa_wide --check-only
python run-benchmark.py flaggems --op sdpa --replays 7
python benchmarks/flaggems/attention_probe.py  # expected nonfinite dQ and dK on dev32
python benchmarks/flaggems/attention_probe.py --warps 1
python benchmarks/flaggems/attention_probe.py --wide
python benchmarks/flaggems/pointer_probe.py
python benchmarks/flaggems/pointer_probe.py --save  # saved-output diagnostic
for arm in ref vtc; do
  python benchmarks/flaggems/attention_reference.py "$arm"
  python benchmarks/flaggems/attention_reference.py "$arm" --scales
  python benchmarks/flaggems/attention_reference.py "$arm" --wide  # resource limit on ref
done
(cd flaggems-vtc && PYTHONPATH=src python -m pytest -q --quick tests/test_scaled_dot_product_attention.py -k 'legacy or vtc')
(cd flaggems-vtc && PYTHONPATH=src python -m pytest -q --quick tests/test_attention_mask_broadcast.py -k 'sdpa or broadcast_gqa')
```

### FlashAttention

Four primal definitions cover 13 FP16 comparisons. The VTC endpoints
differentiate Q, K and V. Lengths, masks, ALiBi slopes, page metadata
and Philox state are passive. Existing standalone ATen callbacks can
accept unrelated saved statistics, bias gradients, dropout formats
and a different causal alignment. They remain independent. The runner
requires generated launches in every VTC case. It checks log-sum-exp
as an auxiliary output against FP64 in addition to checking attention
and all three input gradients.

* Dense `flash_fwd_kernel` has three direct comparisons with the
  small ATen backward. Grouped heads and the alternative backward have
  separate dQ and dK/dV kernels. Compare causal inputs of equal length
  because the two interfaces align unequal lengths at opposite corners.
  The dense kernel uses bottom-right alignment. Rounding the query
  length to the tile size dropped legal keys for a 65 by 65 problem
  with 32 by 16 tiles. Relative output error against FP64 was 0.2630
  in the frozen primal and 0.000232 using the true length. This is
  a primal indexing defect whose visibility depends on the selected
  tile. The fork also uses the real V strides, explicitly zeros padded
  head lanes and indexes debug dropout by query and key coordinates.
  Keep the original autotuner. The original configurations exhausted
  shared memory at D=256 on this GPU. A 16 by 16 option with one stage
  covers heads rounding to 256. The tests also exercise ALiBi, softcap,
  sliding windows, shared storage, grouped single-token queries and
  dropout using the returned Philox state.
* Packed THD `flash_varlen_fwd_kernel` uses explicit addresses in
  place of `tl.make_block_ptr`, removed in this Triton build. The
  unmodified frozen packed forward fails before AD. On that arm,
  compute output and log-sum-exp per sequence with two frozen dense
  launches outside the measurement. Then run the actual packed
  handwritten backward. The ATen ABI consumes head-major statistics.
  The separate pair of kernels reads token-major statistics. Both
  arms prepare the specified layout before timing. The caller's
  segment origin is also needed when truncating a non-paged key
  sequence. Cache masks now compare against a scalar sequence length,
  since indexing that scalar raised a rank error. Border dropout
  used swapped row and column starts and omitted reciprocal keep
  scaling. The corrected indexing and scale let the VJP replay the
  same mask at a different tile size. The fork tests include
  repeated pages, truncated segments and sign-encoded dropout.
* `flash_split_stage` isolates `flash_fwd_splitkv_kernel` with one
  complete KV partition, one head and a low-precision output. The
  full `flash_split` family uses the original partition heuristic
  and FP32 split buffers. Replay the partition kernel once inside
  backward, generate the VJP of `flash_fwd_splitkv_combine_kernel`
  on both values and log-normalizers, then seed both partial outputs.
  The two-stage chain gets only a full backward ratio. No extra
  user-managed state survives the forward call. Fork tests also
  seed the per-split normalizers independently and verify partial
  activity, single-token head swapping and empty causal partitions.
* The combined reverse needs finite traversal bounds. Dynamic
  sequence loops exceeded the internal tape offset range. Pass
  sequence bounds only to reverse and index the same traversal
  from zero. Selecting different loops at runtime for full and
  boundary splits produced unsupported uses of the Triton tape
  through `memref.cast` and, after bounding the loops, `scf.yield`.
  The differentiated launch uses the existing masked branch for
  all partitions. The normal primal keeps both paths. Supporting
  bounded scratch across conditionals could preserve the interior
  path. See the standalone probes below. The original reduced
  variants fail before execution on dev32.
* The selected quick tests including fork regressions passed 32
  dense checks with four platform skips, nine packed checks, 27
  partition checks and 38 merge or chain checks. Regular dense
  and packed cases passed FP16 tail and dense plus BF16 tail.
  The CLI records the actual launch order and timing scopes.

```bash
python run-benchmark.py flaggems --op flash_dense flash_gqa flash_causal flash_wide flash_separate --check-only
python run-benchmark.py flaggems --op flash_packed flash_packed_gqa flash_packed_causal flash_packed_separate --check-only
python run-benchmark.py flaggems --op flash_split_stage flash_split flash_split_gqa flash_split_causal --check-only
python run-benchmark.py flaggems --op flash_dense flash_gqa flash_split --replays 7
python benchmarks/flaggems/flash_reference.py ref
python benchmarks/flaggems/flash_reference.py vtc
python benchmarks/flaggems/flash_reference.py ref --packed  # removed block pointers
python benchmarks/flaggems/flash_reference.py vtc --packed
python benchmarks/flaggems/conditional_probe.py branch
python benchmarks/flaggems/conditional_probe.py loop
python benchmarks/flaggems/margin_probe.py bounded
python benchmarks/flaggems/margin_probe.py mask
(cd flaggems-vtc && PYTHONPATH=src python -m pytest -q --quick tests/test_flash_attn_varlen_func.py tests/test_flash_attention.py -k 'flash_attn_varlen_func or vtc or test__flash_attention_forward or splitkv or gqa_alibi_softcap or flash_fwd_dropout or nonsquare_qk or foward_swa')
```

The frozen FlashAttention CPU-oracle group also passed all 48 selected
tests at the reference revision. To rerun, set `PYTHONPATH=$PWD/src` in
`flaggems-ref` and pass `-k test_flash_attention_backward_cpu_oracle` to
`python -m pytest -q --quick tests/test_flash_attention_backward.py`.

### Packed LU and time-major convolution

* `lu_lower` and `lu_upper` use the two original extraction JITs. In
  each isolated comparison the original fused unpack gradient receives
  only the matching output cotangent. The joint `lu_unpack` uses two
  independent seeds and one packed gradient. The VJPs run at separate
  zero points, since the entries selected by the two triangular masks
  depend only on the row, column and matrix sizes. Only the first launch
  can assume a zero gradient. Leave the pivot and permutation paths
  passive. The output masks skip missing gradients. Both rectangular
  orientations and the joint comparison passed in FP32 and FP64 on
  both profiles. There were 242 frozen and 248 fork passes in
  `tests/test_lu_unpack.py` with the matching CUDA solver libraries.
* The original `conv_tbc` start and end indices now live in one shared
  host function. The fast full-row interior grid and the masked boundary
  grid keep their respective primal loads, stores and dot products.
  Use `conv_tbc_boundary_bias` or `conv_tbc_interior_bias` for one
  kernel per side. Activating input, weight and bias invokes three
  original products. In `conv_tbc_joint` the boundary and interior
  launches write disjoint output positions but their input windows
  overlap. Reverse both grids into shared gradients with a zero guarantee
  only on the first. Use FP32 work buffers for low-precision arguments
  and cast once after both contributions. Count these casts separately.
* With the original dynamic trip count both convolution reverses failed
  with `'memref.alloc' op cannot prove a constant upper bound for Triton tape length`.
  For the pullback only, pass the same trip count as a constexpr, the
  kernel width times the number of channel blocks. Use channel tiles
  of at most 32 and one pipeline stage to fit the joint reverse. The
  ordinary forward keeps its dynamic bound and original scheduling.
  Reducing specialization and shared-memory pressure on such loops is
  a compiler opportunity. See the isolated dynamic and bounded tile
  probes below. No explicit user tape is passed. All 24 selected tests
  in `test_conv_tbc.py` and `test_conv_tbc_backward.py` passed, as did
  the five launch comparisons in FP32, FP16 and BF16, plus dense FP32.

```bash
python run-benchmark.py flaggems --op lu_lower lu_upper lu_unpack lu_lower_double lu_upper_double lu_unpack_double --check-only
python run-benchmark.py flaggems --op conv_tbc_interior conv_tbc_boundary conv_tbc_joint conv_tbc_interior_bias conv_tbc_boundary_bias --dtype bf16 --check-only
python benchmarks/flaggems/conv_probe.py joint
python benchmarks/flaggems/conv_probe.py static
```

### Explicit NVIDIA specializations

Invoke the source modules directly. The GeForce test GPU does not choose
these Hopper entries through ordinary dispatch. This validates the kernel
code on CUDA and leaves native Hopper performance open.

* Both NVIDIA GELU definitions retain the original autograd node.
  In the exact path use native `tl.erf`. The approximate path expands
  the constant square as a product. Share the FP32 promotion across
  low-precision uses and retain the FP64 outer value for large inputs.
  The frozen exact primal calls CUDA libdevice erf directly on half and
  bfloat16, which have no matching symbol. The generated path passes
  both, and the paired exact profile uses FP32. The tanh comparison
  passed all three. The GELU quick run passed 20, with 412 skips.
* The NVIDIA vector addition entry and generic `add_backward` with
  unit alpha agree for equal contiguous floating vectors. The latter
  aliases the seed for self and computes other. The generated launch
  receives independent zero points and shadows. The add quick run
  passed 153 with four skips.
* The NVIDIA checked scatter handles a source shorter than the output,
  with enough elements for every true mask entry. Both activities
  are checked against the generic masked fill and the two original
  source launches. Recompute the count and prefix only for multiple
  tiles. The mask, bounds assertion, unused source positions and the
  original grid remain intact. The focused test run passed 32 with two
  skips. Both paths passed paired FP32, FP16 and BF16 and dense FP32.
* `hopper_softmax` explicitly runs the original single-tail autograd
  class for widths 2049 and 4097. The VTC entry takes the logits and
  the matching probabilities. Ordinary zero propagation is important.
  With `strong_zero=True`, an all-negative-infinity row produced zero
  instead of NaN under a zero seed. Disabling that optional policy
  restores PyTorch behavior. Three tests passed, with three hardware
  skips. The added tests also check ties, a dominant final lane and
  noncontiguous cotangents directly on the CUDA implementation.
* `hopper_sqrt` uses the original Hopper YAML through FlagGems'
  `ARCH=9` selector in a dedicated worker. Otherwise this checkout
  supplies no configurations on the test GPU and fails with a missing
  `BLOCK_SIZE`. The reverse retains LibTuner, the 512, 1024 and 2048
  element configurations, align32 strategy and trial parameters,
  and resets its input gradient for every trial. Reuse the output
  at the original point. The public output-only schemas of both
  sqrt and softmax remain independent. The generated cases bind
  directly to the VTC entry, with no extra state on those nodes.

```bash
python run-benchmark.py flaggems --op nvidia_add nvidia_gelu nvidia_gelu_tanh masked_scatter_checked masked_scatter_checked_rows hopper_sqrt hopper_softmax --check-only
python benchmarks/flaggems/precision_issues.py --op nvidia_gelu --arm ref --dtype fp16
python benchmarks/flaggems/precision_issues.py --op nvidia_gelu --arm vtc --dtype fp16
(cd flaggems-vtc && ARCH=9 PYTHONPATH="$PWD/src" python -m pytest -q --quick tests/test_sqrt.py -k vtc_hopper)
```

### Safe normalization and shared-scalar writes

The generic and Turing safe-softmax definitions have a zero output and
zero VJP on a fully masked row. This differs from the ordinary Hopper
softmax above. Enable strong zero here. Feed the actual FP32 saved
probabilities when available. On rounded outputs, use combined reverse
with FP32 logits and seed. Both compare with the original row backward
on the matching value. The Turing streaming entry uses an optional
constexpr replay width, since the row loop has multiple trips.

The frozen generic grid writes at most 4096 columns. The final element
of a 4097-wide row of zeros retains a prefilled sentinel of -123 instead
of 1/4097. Limit its pullback explicitly to the covered width. In the
Turing entry an all-masked prefix followed by a single finite element
produces 4097 NaNs instead of a final probability of one. Avoid the
undefined negative-infinity subtraction by choosing a finite shift for
that empty prefix. The whole-row guard is unchanged. The matched timing
inputs include masked rows, partial masks and dominant logits and avoid
the broken prefix. The fork tests cover the additional prefix case.
All 20 quick tests passed in `tests/test_safe_softmax.py`.

For `fill_tensor_value`, the materialized pointwise wrapper and its
scalar shadow share the value's zero stride. `hopper_fill_tensor` has
one scalar device pointer. Only the value is active. In both cases the
target merely supplies shape and dtype. The original value pullback
calls both stages of the FlagGems sum. Keep the higher-order and
cross-device schemas independent. The full fill suite passed 104
quick tests, with three skips.

The generated scalar sum has substantial cancellation sensitivity.
At 16,384 elements the original FP32 atomic accumulation in the generic
probe exceeded the 3e-6 relative error limit for 27 of 60 random seeds.
Widen FP32 seeds and the scalar point and shadow to FP64, and use FP32
for low-precision inputs. Narrow once. In the independent probe below,
the three sizes had 8, 19 and 32 failures at FP32 and zero at FP64 on
this GPU. Atomic order can change these counts. Both conversions appear
in the complete timing. A block reduction before updating the shared
scalar is a compiler opportunity. Both fill entries and generic safe
softmax passed FP32, FP16 and BF16 on the tail profile and FP32 on
dense. The Turing paths passed both FP32 profiles.

```bash
python benchmarks/flaggems/safe_probe.py
python benchmarks/flaggems/fill_probe.py --samples 60
python run-benchmark.py flaggems --op safe_softmax turing_safe_softmax fill_tensor_value hopper_fill_tensor --check-only
```

### Interpolation and subtraction

The original interpolation node dispatches five arithmetic kernels for
tensor weights and two for scalar weights under the FlagGems CUDA
registrations. The VTC pullback uses the original materialized tensor,
scalar head or scalar tail kernel and the same branch test. Preserve
the node's operands and the public direct backward. Use distinct
read-only points if two arguments share storage, and return gradients
in the requested activity order. Tests include a negative scalar, the
0.5 boundary, weight gradients, partial activity and broadcasting.
All 33 quick tests in `test_lerp.py` passed.

The six subtraction definitions include two real operands, either
scalar placement and three combinations of real and complex tensors.
They have affine derivatives. Separate zero points suffice, with
only the passive scale and component types determining the Jacobian.
The two real stores of the complex kernels consume private seeds.
The interleaved input views and shadows retain matching strides.
The scaled complex gradient follows from reversing the original
products. There is no hand-coded conjugation or added saved tensor.

The frozen real subtraction pair and the scalar-first case launch one
multiply. For `sub_ts` the original node simply views the incoming
cotangent. Its ledger points to that host callback. The runner verifies
that exactly the original forward ran on the frozen side, versus one
combined VTC launch returning the value and input gradient.
The complex multiply copies a Python scalar to CUDA and cannot be
captured. Both sides use eager GPU timing there. Suppress the isolated
ratio for the two mixed forms because of component extraction on the
original side. All 218 quick checks in `test_sub.py` and
`test_sub_backward.py` passed, including complex coefficients,
broadcasts and nonuniform strided cotangents.

Both shapes passed in FP32, and the real cases also passed FP16 and
BF16 tails. A nine-case timing smoke verified the scopes and registered
primitive order. The launch logs are per-decision evidence even when
the frozen code calls generic primitives such as multiplication.

```bash
python run-benchmark.py flaggems --op lerp_tensor lerp_head lerp_tail sub sub_st sub_ts --check-only
python run-benchmark.py flaggems --op sub_complex sub_complex_real sub_real_complex --config dense --check-only
python run-benchmark.py flaggems --op lerp_tensor sub sub_ts sub_complex --replays 7
```

### Special products and the Hurwitz zeta recurrence

* All three tensor/scalar forms of `special_xlog1py` differentiate
  the original product of x and the log of 1 + y. The frozen final
  zero-value selection at x = 0 erases the x slope if differentiated
  literally. On the regular domain the product already gives the
  correct value there. Use a constexpr to differentiate the product
  before that presentation rule, keeping the complete forward selection
  for zeros, NaNs and singular arguments. Use the saved operands and
  only the requested activities. The frozen VJP has five, two or three
  registered primitive launches. The tensor-first scalar case requires
  eager timing for a scalar copy. All 76 selected tests passed in the
  three `test_special_xlog1py*` files. Both profiles passed in FP32
  and the tails passed in FP16 and BF16.
* The original flat and strided zeta JITs both failed AD at their grid
  stride loop with `could not compute the adjoint for this operation`
  on `scf.while`. The two loop forms below reproduce this outside
  FlagGems. Express the program count as a range. For each grid in
  reverse use its known maximum visits with the existing masks.
  On finite x > 1 and finite q > 0, nine increments bring each
  unfinished q to at least nine, even if floating-point rounding
  absorbs a tiny positive fraction. One more guarded increment covers
  equality. The original unbounded recurrence stays in the general
  path. Use exp of the log times the exponent for positive bases
  only, to avoid the missing reverse rule for external power.
  The Bernoulli terms, convergence masks and dtype choices are shared.
* `positive_zeta_vjp` takes the original matching tensors and seed.
  It requires the positive domain and dense nonoverlapping q storage
  in the strided case. The original node for negative arguments
  remains separate. The order is passive, as in the only supported
  reference derivative. The reference invokes zeta again at a shifted
  order. Its complete CUDA VJP has five Triton launches. Strided
  comparisons include stride metadata copies in eager GPU timing.
  Flat and strided FP32 and FP64 comparisons passed on both profiles,
  and 32 quick tests passed in `tests/test_special_zeta.py`.
  Supporting active while loops or proving their bounds in the
  compiler would reduce the need for caller specialization.

```bash
python benchmarks/flaggems/while_probe.py grid
python benchmarks/flaggems/while_probe.py recurrence
python benchmarks/flaggems/while_probe.py bounded
python run-benchmark.py flaggems --op xlog1py xlog1py_ts xlog1py_st --dtype bf16 --check-only
python run-benchmark.py flaggems --op zeta zeta_strided zeta_double zeta_strided_double --check-only
```

## Experimental in-place CUDA vectors

The experimental modules export separate in-place JIT definitions, even when
an out-of-place ATen operator has the same math. We matched 18 of these
programs to generic explicit FlagGems VJPs. GELU has one definition and
two compile-time branches. These launches have no autograd node of their
own. Call `inplace_vjp` with the **pre-overwrite** input. The benchmark
keeps it and runs the forward on a copy on both sides. It covers contiguous
CUDA real data, outside the upstream CPU or unsupported-layout branches.

* The read/write argument uses combined reverse. Its shadow contains the
  incoming cotangent, so it cannot be declared zero-initialized. Reverse
  may overwrite both point and shadow. Make private copies and include
  them in full VJP time. The kernel-only metric omits these copies.
  Handwritten sigmoid, reciprocal root and ReLU use the actual output.
  Threshold keeps the two device scalars and uses eager GPU timing.
  Exponential has no dedicated scalar VJP. Compare against the three
  genuine 1×1 matrix exponential backward stages, separately from the
  one-launch group.
* Take leaky ReLU's scaled branch at the kink, and make erf's choice of
  absolute value at zero agree with its sign. For tanh GELU the original
  ratio becomes infinity over infinity at −20. Evaluate the same ratio
  on the magnitude and restore its sign. Sinc at 0.0001 had a VJP of
  −0.000767 against −0.000329. Use the even primal series for phase
  below 0.25 in magnitude. Keep comparison points on a 1/64 lattice
  for the cancellation-prone reference. The unrounded inputs remain
  in the VTC regression test. The frozen FP16 and BF16 gradients failed
  even on the lattice, with normalized peaks 0.007076 and 0.03138.
  The paired sinc and scalar-matrix exponential profiles are FP32.
* Rationalize the initial root of inverse erf, including the small
  argument limit of −log(1−r)/r, and keep the two Newton iterations.
  The approximation is checked for |x| ≤ 0.875. At 0.9999 the VJP of
  the finite approximation is about 1715.17 against 1715.42 in double
  precision, beyond the error budget. Preserve infinite function
  values at ±1. Pole derivatives and the far tails remain outside the
  validated range.
* Both FP32 shapes passed all 19 pairs. The 17 other comparisons
  passed FP16 and BF16 tails. All 57 VTC tests passed, including
  strided seeds, repeats, zero seeds and storage checks. Frozen suites
  included a known noncontiguous rad2deg failure (tuple has no
  attribute `value`). It does not occur in the contiguous comparison.
  Shared memory pressure caused transient test failures. Rerunning
  the affected suites gave 664 passes and one skip. The negative
  operator compile tests also need an in-process Inductor compiler
  here. When changing checkouts, a cached compiled SiLU graph expected
  the reference strides. The isolated fork rerun had 191 passes,
  74 skips. Keep a distinct Inductor cache for each revision.

```bash
python run-benchmark.py flaggems --op experimental_gelu_inplace experimental_gelu_tanh_inplace experimental_erfinv_inplace --check-only
python run-benchmark.py flaggems --op experimental_exp_inplace experimental_cos_inplace --replays 7
(cd flaggems-vtc && PYTHONPATH=src TORCHINDUCTOR_COMPILE_THREADS=1 TORCHINDUCTOR_CACHE_DIR="$(mktemp -d)" python -m pytest -q --quick tests/test_vtc_experimental_inplace.py tests/test_{silu,silu_backward}.py)
```

## Flat experimental outputs and integer boundaries

* The experimental arctanh log difference is differentiable despite
  the unsupported external instruction in the generic entry. Use
  combined reverse of the out-of-place SiLU, softplus, threshold,
  arctanh and inverse-erf vectors, with beta, threshold and value
  passive. Inverse erf keeps the unused high polynomial's root off
  its singularity at zero. Sigmoid reuses its real saved output.
* Both generic `frac_func` and `trunc_func` originally failed with
  `no reverse derivative for external function __nv_truncf`.
  [Isolated reproducer](trunc_probe.py) uses the same expression in
  32 lanes. In both primals express truncation with floor for
  nonnegative values and ceil otherwise, matching the experimental
  vector implementations and preserving the FP32 computation type.
  A reverse rule for libdevice truncation would remove the need for
  this caller-side change.
* The generic handwritten fractional-part callback returns its seed,
  including at integer inputs. Use that callback with both primals.
  Report a joint value and VJP time and verify the generated variant
  emits a single combined-reverse launch. The ordinary fork autograd
  path also uses VTC and tests higher-order propagation through the
  seed. The truncation comparator instead explicitly fills a fresh
  buffer with zeros. The generated VJP has a zero-initialized input
  shadow. Both generic rules are point-independent by ATen convention,
  so their original backward APIs still need no saved input. Check the
  generated kernel name as well as zero values in the upstream
  truncation profiler regression.
* All ten definitions passed both FP32 profiles and FP16 and BF16 tails.
  Experimental frac and trunc also passed both FP64 profiles. The 26
  vector regressions passed. Frozen frac, trunc, arctanh, atanh backward,
  softplus and threshold selections gave 410 passes and 19 skips. On the
  fork the four generic frac/trunc suites gave 89 passes and 16 skips.

```bash
python benchmarks/flaggems/trunc_probe.py external
python benchmarks/flaggems/trunc_probe.py native
python run-benchmark.py flaggems --op experimental_arctanh experimental_erfinv experimental_silu experimental_threshold experimental_softplus --check-only
python run-benchmark.py flaggems --op experimental_frac_double experimental_trunc_double --config dense --check-only
python run-benchmark.py flaggems --op frac experimental_frac experimental_trunc trunc experimental_sigmoid experimental_cos_inplace --replays 5
```

## Experimental binary vectors

* Fourteen cases cover seven definitions. The two multiply programs
  share the generic tensor comparator via the existing explicit-tuple
  adapter. Include single-sided activity on either tensor and a passive
  Python scalar. Base-two logaddexp uses one ordering for the maximum
  and the absolute difference so equal inputs retain both contributions.
* Three xlogy definitions distinguish the ordinary result, the in-place
  tensor update and the in-place scalar update. Keep the ordinary product
  on positive finite log arguments so its multiplier derivative survives
  at zero. The original zero branch is still taken for exceptional
  arguments. Test nonpositive and nonfinite logarithm domains separately
  before extending the comparison beyond positive finite arguments.
  The destination's private shadow must be seeded even if only the
  right operand is active. The handwritten path runs once per active
  tensor.
* The experimental xlog1py kernel has an FP32 pointer interface after
  expansion. Test three activity patterns through that one definition.
  The reference uses the unmodified `_SpecialXlog1Py.backward` with
  the matching saved operands and scalar flags, avoiding an unrelated
  generic forward. Keep CUDA primitive registration identical to the
  generic benchmark. This costs five, two or three handwritten launches.
* Both FP32 shapes and the two lower precision tails passed in all
  14 cases. All 25 new tests passed, including broadcast reductions,
  repeated and zero VJPs. Across eight upstream quick suites the
  frozen code had 304 passes, 88 skips and 15 known tuple failures
  in multiply. The fork had 372 passes, 88 skips and four generic
  BF16 logaddexp2 differences on broadcast inputs, including the
  explicit functional form. See the earlier rounding analysis and
  the independent checks in `test_logaddexp2_vtc_broadcast_accuracy`.
  The experimental tensor profiles and generic native broadcast
  tests have different reduction and rounding paths.

```bash
python run-benchmark.py flaggems --op experimental_logaddexp2 experimental_multiply_left experimental_multiply_right experimental_multiply_scalar --check-only
python run-benchmark.py flaggems --op experimental_xlogy_inplace experimental_xlogy_right_inplace experimental_xlogy_scalar_inplace experimental_xlog1py experimental_xlog1py_st experimental_xlog1py_ts --dtype bf16 --check-only
(cd flaggems-vtc && PYTHONPATH=src python -m pytest -q --quick tests/test_vtc_experimental_binary.py tests/test_logaddexp2.py -k vtc)
```

## Experimental geometry and normalization

* The seven CUDA definitions have eight matched cases. Use the original
  launchers with bound reverse entries for the patch grid, nearest
  sampler, replicated borders, singleton insertion and permutation.
  Integer metadata is passive. Widen the point and shadow together for
  low-precision scatters with repeated addresses. For copy, only the
  source of the full overwrite is active. Compare widening conversions
  using the dtype conversion backward. The generic materializing
  reshape callback covers singleton insertion. A full permutation is
  one component of the packed buffer-view derivative with the permuted
  size and stride table. Both metadata cases use eager GPU timing.
* The frozen nearest-3D backward loses output height 3 when height 9
  is resized to 17. An isolated unit seed there gives all zeros instead
  of a unit at input height 1. Its window at input 1 starts at
  floor(17/9−1) = 0 and visits just three positions, missing height 3.
  See `nearest3d_window` in [reference_issues.py](reference_issues.py).
  The FP32 tail originally failed with relative L2 0.6352 on the hand
  side. Keep the 9→17 case in the fork regression and compare 9→19
  in the paired runner. The dense case uses integer expansion.
* The experimental RMSNorm forward exposes no saved inverse RMS.
  Include the generic forward's statistics recovery in the handwritten
  backward. VTC needs only the original point and weight. The two
  original loops produced `could not compute the adjoint` for
  `scf.while`. Replace them with equivalent bounded loops, preserving
  the 4096-element cap and warp heuristic. Cover 73 and 4099 columns,
  zero rows and all three input/weight activity masks. The existing
  `while_probe.py` isolates the missing loop support.
* The 21 fork tests passed. The related upstream quick selection for
  copy, permute copy, patches, padding, resize and RMSNorm passed 234
  tests with 76 skips. All eight comparisons passed both FP32 shapes
  and FP16/BF16 tails. The experimental log-softmax backward is also
  now a comparator for two existing primals. Its interior case includes
  the dimension relayout and has a full GPU scope only.
* The remaining experimental definitions include a scalar fill and
  zeros-like with no differentiable input tensor, heaviside with no
  ATen derivative, and a separate native dropout backward.

```bash
python run-benchmark.py flaggems --op experimental_rmsnorm experimental_rmsnorm_loop experimental_im2col experimental_replication_pad2d experimental_upsample_nearest3d --check-only
python run-benchmark.py flaggems --op experimental_copy experimental_permute experimental_unsqueeze_copy --check-only
python run-benchmark.py flaggems --op experimental_log_softmax_backward experimental_log_softmax_interior_backward --check-only
(cd flaggems-vtc && PYTHONPATH=src python -m pytest -q --quick tests/test_vtc_experimental_layout.py)
PYTHONPATH=flaggems-ref/src:benchmarks/flaggems python -c 'import flag_gems, reference_issues as r; r.nearest3d_window(flag_gems)'
```

### Dropout and replay of stochastic activations

Nine training or mask-application definitions have 14 comparisons. The
runner verifies the realized mask as well as the values and input VJP.
The CPU oracle distinguishes adjacent Philox counters from interleaved
words and reproduces the channel hash with integer arithmetic. The fixed
seed and counter are launch arguments. Reverse never advances a generator.

* For ordinary dropout, the existing backward ABI supplies the mask and
  scale only. A constexpr branch reads those passive inputs before the
  same scaled product as in training. A zero point is valid because this
  map is linear for fixed decisions. Compare the regular, native and
  experimental explicit derivatives separately. Of the 45 experimental
  definitions, 40 are integrated, two are comparators and three lack
  a differentiable input or a defined derivative.
* Both fused kernels accept a byte mask as a passive saved output in the
  seeded reverse. A separate case covers the mask-only callback. This
  callback uses the generic primal's mask-input specialization just as
  it does for a caller that did not record the seed.
* The in-place dropout and two alpha dropout launches already know the
  four-lane counter layout. They return no mask. Compare replay in VTC
  with the existing dropout forward for recovering the decisions and
  the explicit scaled backward. Similarly the feature dropout comparator
  recovers gates from a unit input using the original channel kernel.
  These four comparisons count both hand launches. The two feature
  alpha application kernels take their existing channel mask as passive
  metadata. The native backward reads a broadcast view of those gates.

**Saved Boolean outputs.** A passive Boolean mask written in forward
should be reusable like a byte mask. On dev32 the 32-lane example below
raises `saved-output-args requires known pointer accesses` for `bool`
and passes for `byte`. This appears to be a saved-output pointer analysis
limitation. The mask-input specialization above preserves the Boolean
ABI and needs no new storage for decisions. Ordinary and fused training
still use their original RNG and launch heuristics.

Both arms passed all 12 non-double comparisons at FP32, FP16 and BF16
and both double cases at FP64. Both shapes passed at default precision.
The upstream quick runs passed 345 tests per checkout, excluding the
opt-in large 64-bit case. The fork also passed 29 targeted tests.

```bash
python run-benchmark.py flaggems --op dropout dropout_native dropout_experimental fused_dropout fused_dropout_1d fused_dropout_mask --check-only
python run-benchmark.py flaggems --op fused_dropout_double fused_dropout_1d_double --check-only
python run-benchmark.py flaggems --op dropout_inplace alpha_dropout alpha_dropout_inplace feature_dropout feature_alpha_dropout feature_alpha_dropout_inplace --check-only
(cd flaggems-vtc && PYTHONPATH=src python -m pytest -q --quick tests/test_vtc_dropout.py)
python benchmarks/flaggems/saved_bool_probe.py bool
python benchmarks/flaggems/saved_bool_probe.py byte
```

### Generic overwrites and two-output acosh

These 15 additional definitions have 20 backward pairs. Each hand side
uses the repository's original explicit derivative or registered callback.
Both arms passed the 15 standard cases at FP32, FP16 and BF16, and five
additional double cases. Both shapes passed at the default precision.
All 52 focused checks passed, including a two-program grid for five log
tiles. The fork's larger quick run had 1173 passes, 48 skips and five
failures. The sign profiler test reported an empty capture and passed on
its own. The remaining four were the previously recorded out-of-place
asinh and log1p rounding differences, including asinh accumulation after
two separately rounded increments. No assertion was relaxed.

* For a single read-write pointer the VJP starts with a copy of the
  original input and a populated shadow. The asinh in-place callback
  already saves the point. Its forward now uses the same sign choice for
  magnitude and restoration at zero. The separate arctanh and atanh
  overwrites already spell the logarithmic ratio with differentiable
  operations. Digamma and I0 retain the original recurrence and
  polynomial regions. I0 uses strong zero for the inactive singular arm.
* Hardsigmoid, hardswish and floating hardtanh select the constant
  branches at their endpoints. Logit selects the unclipped branch
  at equality. Threshold differentiates the generated tensor kernel
  with separate input and output bindings. Floor compares against the
  actual FloorFunction callback with FlagGems zeros_like registered.
* Acosh compares the existing two-output autograd launch, including the
  original point saved as its second result. Only the transformed value
  receives a cotangent. Use a separate point copy since saved outputs
  require disjoint storage. Compare on the smooth real domain x > 1.
  As for the first acosh entry, the unrestricted ATen callback has its
  own conventions at non-real points and remains outside this VJP.
* The original log grid-stride loop gave `cannot prove a constant upper
  bound for Triton tape length`. Retain the device cap and stride and
  specialize the upper bound on trips. For real sgn the comparison mask
  converted to floating point triggered an active `arith.uitofp` adjoint
  failure. Select the same constants with `tl.where`. The probe below
  reproduces both limitations without the library and checks the two
  working forms. Neither transformation uses a user tape.

```bash
python run-benchmark.py flaggems --op arctanh_inplace atanh_inplace asinh_inplace acosh_inplace digamma_inplace i0_inplace --check-only
python run-benchmark.py flaggems --op log_inplace log1p_inplace logit_inplace hardsigmoid_inplace hardswish_inplace hardtanh_inplace threshold_inplace floor_inplace sgn_inplace --check-only
python run-benchmark.py flaggems --op arctanh_inplace_double atanh_inplace_double asinh_inplace_double hardtanh_inplace_double sgn_inplace_double --check-only
(cd flaggems-vtc && PYTHONPATH=src python -m pytest -q --quick tests/test_vtc_overwrites.py)
for mode in runtime static cast select; do python benchmarks/flaggems/overwrite_probe.py "$mode"; done
```

### Alternate inverse-hyperbolic definitions

Six additional VJPs passed their FP32, FP16 and BF16 comparisons and the
dense FP32 case. The upstream quick files gave 633 passes and 43 skips
on each checkout. All 20 additional tests passed, including a forced
two-program grid for both even and masked tile counts.

* At x = −4096 the frozen arcsinh and arcsinh_ both evaluate
  `log(x + sqrt(1+x*x))` as −∞. CPU double gives −9.01091336218.
  The fork evaluates the same logarithm on the magnitude, restores
  the sign, uses the identity below 1e−4 and the large-input asymptote
  above 1e10. The original negative sample stays in the regression test.
  Both launch pairs use ordinary inputs including zero.
* Launch arccosh's portable definition explicitly. At the default
  settings on NVIDIA the wrapper chooses the separate external call.
  The portable kernel's reverse specialization uses Triton square root
  and log and compensates for the rounding of 1+s in log1p. Test
  adjacent-to-one and large finite samples. The external-call kernel
  itself remains blocked.
* The rank-generic arccosh_ program is a direct launch of its pointwise
  fallback. The dense and gapped persistent programs keep the grid cap
  and use a constexpr bound on the original stride loop. For dense
  validation call the same JIT specialization directly because the
  wrapper caches a raw driver launch that bypasses launch_metadata.
  Timings cover backward. The strided pair constructs the same gapped
  point in both steps and the generated shadow keeps those strides.
* Eight more aliases are in [blockers.csv](blockers.csv). Six reach
  external acos, asin, atan, atan2 or acosh without a reverse rule.
  The two arctanh programs first fail on `scf.while`. The independent
  atanh probe fails even without a loop. The corresponding built-in
  reverse rules and support for grid-stride loops would keep these
  original single-function definitions intact.

```bash
python run-benchmark.py flaggems --op arcsinh arcsinh_inplace arccosh_stable arccosh_rank arccosh_flat arccosh_strided --check-only
(cd flaggems-vtc && PYTHONPATH=src python -m pytest -q --quick tests/test_vtc_inverse_hyperbolic.py)
PYTHONPATH=flaggems-ref/src:benchmarks/flaggems python -c 'import flag_gems, reference_issues as r; r.arcsinh_cancellation(flag_gems)'
python benchmarks/flaggems/external_calls.py all
for fn in acos asin atan atan2 acosh atanh; do python benchmarks/flaggems/reproduce.py "$fn"; done
python benchmarks/flaggems/while_probe.py grid
```

### Matrix updates, hypot and RReLU overwrites

The in-place addr kernel reverses the seeded matrix and the two vector
reads in one launch. Accumulate vector contributions in FP32 across both
tile axes. Test all seven nonempty input activities. Hypot takes the
matching forward result as a saved output, with distinct original input
and output pointers. The two one-sided comparisons each use one hand
kernel. The joint comparison uses both and one generated kernel.

The two RReLU launches use the scaled branch at equality to agree with
the standalone VJP. The forward value at zero is unchanged. Evaluation
uses the original mean slope. In training, charge the handwritten side
for recovering the actual slopes from the original four-way Philox
launch before applying the noise derivative. The generated backward
replays its own input, seed and offset. The CPU oracle reconstructs the
random words independently.

All six cases passed both shapes at FP32 and the tail at FP16 and BF16.
All 13 new tests passed. The wider quick files passed 1188 tests on
the frozen tree. Together with the added tests the fork had 1216 passes
and one failure. The out-of-place BF16 hypot broadcast case differed
from the native intermediate rounding and passed on a fresh draw. A
separate fixed seed gives a first reduced value of 0.0439453125 for VTC,
0.044921875 for both the frozen kernel and native, and 0.0447659544
for FP64. Relative L2 over the reduced vector is 0.002716 for VTC and
0.000553 for native. Both pass the existing BF16 limits. This remains
a numerical optimization opportunity for narrow products and reductions.

```bash
python run-benchmark.py flaggems --op addr_inplace hypot_inplace hypot_inplace_left hypot_inplace_right rrelu_eval_inplace rrelu_train_inplace --check-only
(cd flaggems-vtc && PYTHONPATH=src python -m pytest -q --quick tests/test_vtc_updates.py)
for arm in ref vtc; do PYTHONPATH=flaggems-$arm/src:benchmarks/flaggems python -c 'import flag_gems,reference_issues as r; r.hypot_broadcast(flag_gems)'; done
```

### Six additional in-place ldexp definitions

The in-place dispatcher has its own eight tensor programs. Both real
floating-exponent kernels use native exp2 so either or both operands
can be active. For both complex precisions, two more definitions each
handle floating or integer exponents. The complex mantissa is linear
at fixed exponent. Keep the exponent passive and reverse the two real
outputs at the origin. Count the original packing and scale operations
in the full backward, with integer conversion distinguished from a
same-dtype copy. Six pairs passed both shapes and the real FP32 case
also passed FP16 and BF16. The targeted and upstream in-place files
passed 34 checks on the fork.

For the two real integral-exponent launches the original failures also
apply to the in-place programs. Active significand manipulation gives
a `tt.bitcast` adjoint failure for the FP32 program. The double program
has no derivative rule for `__nv_ldexp`. Both are counted as blocked.
No integer exponent receives a cotangent.

**Non-real exponent discrepancy.** The frozen complex backward
multiplies the incoming gradient by the scale. For the real inner
product on complex numbers the VJP requires the conjugated scale.
For g = 1+i and exponent 1−0.5i the frozen value is 2.56044+1.20173i.
The generated reverse and CPU complex128 autograd both give
1.20173+2.56044i. The paired cases use real or integral exponents.
The new fork tests retain non-real coverage with the independent oracle.

```bash
python run-benchmark.py flaggems --op ldexp_inplace ldexp_inplace_double ldexp_inplace_complex ldexp_inplace_complex_double ldexp_inplace_integral_complex ldexp_inplace_integral_complex_double --check-only
(cd flaggems-vtc && PYTHONPATH=src python -m pytest -q --quick tests/test_{ldexp_,vtc_ldexp_inplace}.py)
for arm in ref vtc; do PYTHONPATH=flaggems-$arm/src:benchmarks/flaggems python -c 'import flag_gems,reference_issues as r; r.ldexp_complex_exponent(flag_gems)'; done
python benchmarks/flaggems/ldexp_probe.py bits
python benchmarks/flaggems/ldexp_probe.py libdevice
```

### Remainders at exact truncation boundaries

Four additional fmod definitions yield two VJPs and three joint
forward-plus-VJP cases. The scalar-divisor callback returns its seed on
the host, so the joint measurements include the value in both workers.
The original public forwards retain libdevice for signed zero,
exceptional inputs and extreme quotients. For finite, bounded quotients
the differentiated specialization uses the truncated-quotient reduction.
The tensor and scalar dividend comparisons include the explicit hand
divisor kernel. Low-precision paired inputs use power-of-two divisors
to avoid merging distinctly rounded quotients in the frozen callback.
The fork tests also use unrestricted random finite divisor magnitudes
above 0.5. Both shapes passed at default precision and the four standard
cases passed FP16 and BF16. The fork passed 970 tests with 29 skips.

Two exact multiples exposed a numerical issue in the previously
integrated tensor form as well. At (1.671875, 0.8359375) and
(0.578125, −0.578125), approximate FP32 division can cross the truncation
boundary. The [original integration](https://github.com/vimarsh6739/FlagGems/commit/cd6be6b55)
and the frozen derivative both produced divisor gradients [−1, 0] at
unit seed. [The correction](https://github.com/vimarsh6739/FlagGems/commit/c36d24e33)
uses `tl.div_rn` before truncation and gives the FP64 result [−2, 1].
The small independent probe below demonstrates the change in both
value and gradient. This is an arithmetic choice in the primal.
Preserving correctly rounded divides near discontinuous operations is
important when optimizing generated code.

```bash
python run-benchmark.py flaggems --op fmod fmod_inplace fmod_st fmod_ts fmod_ts_double fmod_inplace_scalar --check-only
(cd flaggems-vtc && PYTHONPATH=src python -m pytest -q --quick tests/test_fmod{,_,_backward,_scalar_}.py tests/test_vtc_fmod.py)
for arm in ref vtc; do PYTHONPATH=flaggems-$arm/src:benchmarks/flaggems python -c 'import flag_gems,reference_issues as r; r.fmod_multiples(flag_gems)'; done
python benchmarks/flaggems/quotient_probe.py normal
python benchmarks/flaggems/quotient_probe.py exact
```

## Persistent division, partial triangular overwrites and incomplete gamma

* Eight additional division definitions cover both out-of-place launches,
  all four in-place kernels and the two pointwise scalar overloads.
  The persistent loops with active tensor divisors initially failed to
  bound the compiler's internal scratch ("cannot prove a constant upper
  bound for Triton tape length"). Five kernels now retain per-program
  counts in the forward and have a constexpr upper bound with a masked
  partial wave for reverse. The runtime scalar needs no change. The
  standalone runtime and static overwrite probes below exhibit this
  loop limitation. Teaching reverse mode to bound grid-stride scratch
  from the launch could remove the specialization. A forced two-program,
  five-tile test checks a fully masked final iteration.
* Equal shapes use the one-launch tensor VJP. The handwritten broadcast
  callback expands a rank-zero tensor, computes both adjoints and
  reduces one, even when it subsequently discards that result.
  Both workers register the same primitives. The FP64 profiles leave
  the three torch divides native because the registered kernels cast
  to FP32 and miss the FP64 bound by up to 8.7e-8 relative L2.
  All GPU work enters the comparison. The transposed in-place case
  directly launches the generic kernel bypassed by the portable wrapper.
* In the frozen raw launcher, changing the divisor from transposed to
  broadcast could retain the old specialized unit stride. Maximum error
  was 0.985 with cache reuse and 1.31e-10 on a cold launch. The
  [fork fix](https://github.com/vimarsh6739/FlagGems/commit/53552ddd4)
  includes the layout in both launcher keys. The regression now sees
  1.31e-10 on either call. The frozen division files passed 497 tests
  with 22 skips. The fork passed 529 with 22 skips and the previously
  observed same-dtype BF16 broadcast failure. At seeds 0–5 and 145, all
  112 reduced VTC divisor entries match the once-rounded FP64 oracle.
  The frozen callback and BF16 torch each differ on 60 entries. The
  additional 35 division tests passed, including individual activities,
  broadcasts and expanded views.
* The three in-place tril kernels store constants into a subset of
  the matrix. Reverse starts with a populated shadow and private
  storage of matching layout. The untouched entries pass through.
  The flat strided route is a direct CUDA launch of the definition
  normally selected on Ascend. 205 tests passed with two skips.
* Both incomplete gamma overwrites use the original shape parameter
  as a passive point and differentiate the second argument on the
  positive finite domain. The upper-tail power series loses accuracy
  at large arguments. Its paired range runs through 3.5. Lower gamma
  uses strong zero to suppress an inactive singular continued fraction.
  Its two active powers with exponent −1 are expressed as reciprocals
  for reverse because __nv_powf has no rule. The public forward
  retains the original calls. Twelve tests passed.
* Both default shapes passed in each checkout for these 15 cases.
  The eight standard division cases and three triangular updates also passed FP16 and BF16 tail. The
  lower gamma case passed the two additional precisions.

### Frozen target gradient race

The dense multi_margin_mean comparison intermittently failed in a
clean checkout. In the hand backward, a vector store clears the
target slot before another store replaces it with a reduction. The
stores can occur in different warps without ordering. In 96 repeats
at 512 × 1024, p=2, the [probe](margin_store_probe.py) found 38
mismatches across 23 rows. Every mismatch was a target zero.
At 2048 × 256 both p=1 and p=2 exhibited the same failure. Counts
depend on scheduling. The same kernel with one warp had zero
mismatches across all tested shapes and both powers. The paired
runner therefore issues the frozen JIT with one warp for these two
cases, retaining its block size and grid. This launch choice affects
the timing baseline. Both default shapes, FP16 and BF16 tail passed.
No reference source was edited.

```bash
python run-benchmark.py flaggems --check-only --op true_divide_flat true_divide_general true_divide_inplace true_divide_inplace_generic true_divide_inplace_scalar true_divide_inplace_tensor div_ts div_st div_ts_double div_st_double
python run-benchmark.py flaggems --check-only --op tril_inplace_tile tril_inplace_strided_tile tril_inplace_strided_flat igamma_inplace igammac_inplace
(cd flaggems-vtc && PYTHONPATH=src python -m pytest -q --quick tests/test_{div,div_backward,divide,true_divide,igamma_,igammac_,tril,tril_backward,vtc_division,vtc_gamma_inplace,vtc_tril_inplace}.py)
for arm in ref vtc; do PYTHONPATH=flaggems-$arm/src:benchmarks/flaggems python -c 'import flag_gems,reference_issues as r; r.division_launcher(flag_gems); r.division_broadcast(flag_gems)'; done
python benchmarks/flaggems/overwrite_probe.py runtime
python benchmarks/flaggems/overwrite_probe.py static
python benchmarks/flaggems/margin_store_probe.py
python run-benchmark.py flaggems --op multi_margin multi_margin_mean --config dense --check-only
```

## Renormalization by row, axis or selected embedding

* The embedding row kernel receives sorted indices and visits each
  selected row once even for duplicate IDs. Its reverse uses private
  copies of the pre-mutation point and populated shadow. One case
  selects every row, allowing an isolated comparison to _renorm_bwd_row.
  The other cases call the full bridge, including a repeated index
  sort on the generated side. The reference copies then updates rows
  or builds byte flags then launches the fused kernel. Only the
  original pre-mutation clone and indices cross the autograd boundary.
  Like the primal, comparison widths stop at 65,536. A larger width
  explicitly errors on the generated route.
* The frozen general power computes the norm of [2, 0, …] as slightly
  greater than the limit of 2 at order 3.5. It stores 1.99999976
  and its first generated VJP returned nearly zero at unit seed.
  The mathematical norm is exactly 2 and the VJP is 1. The handwritten
  callback also gives 1 using base-two powers. Using exp2 and log2 for
  general powers in the original JIT fixes this boundary in both
  directions. The L2 arithmetic is unchanged. The two public entries
  and strided cotangents passed 24 tests with three skips.
* Row norm alone reuses its output against the vector norm backward.
  The ordinary renorm operator replays its norm stage, reverses the
  scaling with both inputs active and accumulates the norm contribution
  into the existing input shadow. Its profiler test now requires those
  exact three launches, including the two generated entries and no
  handwritten fallback. The two distinct in-place definitions also
  differentiate without saving intermediates. Give their plane and
  tile loops constant extents. Use explicit positive powers for AD and
  choose the zero subgradient at an L1 zero. The standalone row, full
  chain and both overwrites passed both FP32 shapes at orders 1, 2
  and 3. All except the FP32 row-output path also passed FP16 and
  BF16 tail. The fork tests additionally cover order 3.5.
* The raw frozen renorm suite had 23 compilation failures because
  SELF_STRIDES.value receives an unwrapped tuple. The common
  [host adapter](compat.py) supplies explicit constexpr tuples without
  changing the JIT. The 40 new tests and 21 full-file FP32 backward
  selections passed on the fork. The BF16 quick suite had 37 passes
  and six failures against same-dtype intermediates. A rerun with
  the CPU option including the new tests had 73 passes and ten failures.
  The number varies with random draws. No numerical assertions changed.
  For two inputs of 0.75 and seed 1.0078125, intermediate BF16 dot
  rounding yields −0.0017395 in torch and the reference. VTC gives
  zero and double autograd gives 4.48e-8. The original primal lacks
  the 1e-7 norm offset used by torch for clipping. At seed 417, on
  4,096 independent two-element reductions, VTC relative L2 versus
  FP64 is 0.00081–0.00102 across the three powers, compared with
  0.00114–0.00146 for same-dtype torch.

## High-multiplicity Cartesian scatter

A repeated dense validation of the generic K>8 Cartesian product
caught an intermittent failure at input 8. Each destination has 512
contributors. In 64 repeats, the original hand FP32 scatter exceeded
the 3e-6 relative bound twice, and [the initial generated path](https://github.com/vimarsh6739/FlagGems/commit/63acbdc66)
four times. Peak errors were 4.69e-6 and 6.17e-6. These counts depend
on atomic order. [The new packed route](https://github.com/vimarsh6739/FlagGems/commit/96f62de8f)
uses double accumulators for CUDA FP32 inputs. The runner calls
the frozen callback with the same promoted seed, returning FP32
adjoints and including the conversions in full-backward timing.
Both widened paths achieved peak relative L2 4.33e-8 in 64 repeats.
Lower-precision inputs continue to accumulate in FP32. The fork passed
64 tests. Block-local reductions before the scatter could remove some
atomic traffic while controlling cancellation.

```bash
python run-benchmark.py flaggems --op embedding_renorm_row embedding_renorm_duplicate embedding_renorm_flags --check-only
python run-benchmark.py flaggems --op renorm_norms{,_l1,_cubic} renorm_scale{,_l1,_cubic} renorm_last{,_l1,_cubic} renorm_tile{,_l1,_cubic} --check-only
(cd flaggems-vtc && PYTHONPATH=src python -m pytest -q --quick tests/test_{embedding_renorm_,embedding_renorm_backward,vtc_embedding_renorm,renorm,renorm_,vtc_renorm,cartesian_prod}.py)
(cd flaggems-vtc && PYTHONPATH=src python -m pytest -q tests/test_renorm.py -k 'dtype1 and backward')
for arm in ref vtc; do PYTHONPATH=flaggems-$arm/src:benchmarks/flaggems python -c 'import flag_gems,reference_issues as r; r.embedding_renorm_threshold(flag_gems); r.renorm_rounding(flag_gems)'; done
python benchmarks/flaggems/cartesian_precision.py ref
python benchmarks/flaggems/cartesian_precision.py ref --widen-reference
python benchmarks/flaggems/cartesian_precision.py vtc
python run-benchmark.py flaggems --op cartesian_prod_generic --config dense --check-only
```

### In-place put

The VJP calls the original scatter with a private, seeded destination
shadow. Replacement needs unique indices. Accumulation also covers
repeated and negative indices. The original public validation and
mutations remain intact. The complex path retains both component
launches. Transposed and uncoalescible 10-D instances use the same
layout code as the primal. For the latter the host creates device
metadata at launch, so compare the full eager GPU work only.
The frozen noncontiguous backward reads positional shape and stride
tuples via `.value` and needs the same constexpr binding as renorm.
No kernel arithmetic changes on the reference side. Both profiles
passed all five FP32/complex64 comparisons, as did the four real
comparisons in FP16 and BF16. The fork passed 110 upstream and 30
focused tests including double precision and separate activities.

```bash
python run-benchmark.py flaggems --op put_inplace put_inplace_{add,transpose,layout,complex} --check-only
(cd flaggems-vtc && PYTHONPATH=src python -m pytest -q --quick tests/test_{put_,vtc_put_inplace}.py)
```

### Split cumulative sums and products

* Two standalone single-kernel comparisons isolate independent block
  totals. The manual sum VJP broadcasts each seed over the appropriate
  slice. As for the raw product reduction, prepare the manual product
  training counts outside timing and verify those extra launches. The
  generated path needs no such state.
* Six complete, three-stage comparisons cover wide rows, flat partitions
  and interior axes. The row scan contributes to the input directly and
  through the prefix. Only the first contribution starts at zero. The
  flat and interior scans must propagate through both result stores of
  the first scan and retain the cotangent of the untouched first tile.
  The runner checks the exact forward, replay and derivative order.
  Product replays two internal stages and reuses available outputs.
  The linear sum has no replay. FP32 tail and dense passed all eight
  cases. The fork passed 12 focused tests including restricted grids,
  zero factors and partial groups. Upstream quick ran 98 passes and 178
  skips.
* **Compiler loop bound.** Both product row kernels failed with
  `'memref.alloc' op cannot prove a constant upper bound for Triton tape length`.
  The end was the minimum of a runtime row length and a CTA boundary.
  Their gridding already computes the number of tiles per CTA. In the
  fork it is constexpr. Iterate exactly that many tiles, keeping the
  masked loads of one and masked stores on excess lanes. No gridding,
  reduction order of live data or tuning changes. The isolated dynamic
  probe fails on dev32 and the static one matches FP64. Inferring the
  bound from the masked range could eliminate this caller change.
* **Separate upstream numerical issue.** On the frozen 16,386-element
  row with alternating 0.5 and 2, cumulative products must alternate
  between 0.5 and 1. The striped probe found 30,724 nonfinite values
  across two rows, first at column 1,024. A striped parallel reduction
  can group large or small factors together before multiplying across
  lanes. The comparisons include signed inputs, zero factors and sparse
  reciprocal pairs to keep all intermediate magnitudes representable.
  The failing dense reciprocal pattern is retained below.

```bash
python run-benchmark.py flaggems --op cum{sum,prod}_{blocks,rows_long,flat_long,axis_long} --check-only
(cd flaggems-vtc && PYTHONPATH=src python -m pytest -q --quick tests/test_{vtc_partitions,cumsum,cumsum_backward,cumprod}.py)
python benchmarks/flaggems/partition_probe.py dynamic
python benchmarks/flaggems/partition_probe.py static
PYTHONPATH=flaggems-ref/src python benchmarks/flaggems/partition_probe.py striped
```

### Activation aliases, independent pointwise kernels and shared parameters

The 20 additional comparisons exercise 19 distinct kernels in
[aliases.py](aliases.py). Alternate entries use the existing callback
for the same mathematical function. The two checkouts run the same
primal entry and presentation of each gradient.

* ReLU6 uses hardtanh on [0, 6], SELU uses ELU with the original
  constants and the clip variants use their corresponding clamp
  callbacks. The primals use ordered choices to give the saturating
  branch at the ReLU6 bounds, the negative branch at SELU zero and
  the input at both clip bounds. Tests pin the original flat SELU and
  ReLU6 NaN behavior. Keep an independent point before overwrite.
  Expit uses native `tl.exp2` in the same base conversion since the
  external exponential has no reverse rule. Use its saved result and
  the sigmoid callback.
* PReLU in `ops/prelu.py` has an independent NCS grid. The public
  forward retains its identity choice at zero including the sign of
  zero for negative weights. A constexpr choice selects the equivalent
  lower branch at the kink for differentiation, matching the upstream
  callback. The comparison is two-dimensional because the callback
  expects channels last. Include the required batch or shared reduction
  of its per-element weight contributions. The generated reverse updates
  both gradients directly. Fork tests include spatial dimensions,
  individual activities, repeated calls and zero seeds.
* The two square kernels and base-two exponential use the corresponding
  fixed-operand power VJPs. The latter uses the matching forward output.
  Complex absolute value is the two-component L2 norm. It reuses the
  magnitude and keeps zero radii out of the singular sqrt. The real
  kernel selects its existing zero expression at the origin.
  Native channel shuffle uses the library's inverse permutation,
  masked scale the native dropout transpose and negative the cached
  negation callback.
* The original `special_gammaln` expansion differentiates directly
  through reflection, the polynomial and shifted Stirling series.
  The comparator is `lgamma_backward` with registered multiplication.
  The incomplete gamma case activates only the positive argument, so
  the external call on the passive shape needs no reverse. Both sides
  of the series/fraction switch and inactive singular terms are tested.
* Six more definitions fail with missing reverse rules for
  `__nv_lgammaf`, `__nv_pow` or `__nv_powf` in the alternative
  log gamma or float power entries. [Blockers](blockers.csv) gives
  each command. The standalone special function probe reproduces each
  without FlagGems. A rewrite for external base-two exponential could
  also remove the small expit adaptation.
* Both profiles passed the 20 comparisons at their default precision.
  Fourteen also passed FP16 and BF16 tails. The fork passed all 21 new
  tests and 655 upstream quick checks with 8 skips. One additional
  upstream case fails identically on the frozen tree. Unsigned byte
  negation stores all zeros for [0, 1, 2, 127, 128, 199, 255] where ATen
  wraps modulo 256. The frozen load negates a float cast before the
  unsigned store. This integer-only discrepancy is outside the VJP.

```bash
python run-benchmark.py flaggems --op negative absolute absolute_complex relu6 relu6_inplace selu selu_inplace clip clip_min clip_max prelu_channels prelu_shared special_expit special_gammaln special_gammainc native_channel_shuffle masked_scale exp2 square square_half --check-only
(cd flaggems-vtc && PYTHONPATH=src python -m pytest -q --quick tests/test_{vtc_aliases,absolute,prelu,negative,clip,selu,relu6,relu6_,special_expit,native_channel_shuffle,square,exp2,fused_dropout_backward,special_gammaln,special_gammainc}.py)
PYTHONPATH=flaggems-ref/src:benchmarks/flaggems python -c 'import reference_issues as r; r.negative_bytes()'
python benchmarks/flaggems/special_probe.py all
python benchmarks/flaggems/external_calls.py all
```
