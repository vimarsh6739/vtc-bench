# FlagGems

[Performance](performance.md) · [Inventory and open issues](TRACKING.md) · [Operator to source and fork commit](integrations.csv)

The [validation snapshot](validation.csv) records a seed, input digest,
timing scope and worst normalized errors against FP64 for each of the
1,009 default cases. The [coverage ledger](coverage.csv) counts each
definition once. The default checks were run incrementally during
integration. Use the all-operator command below to regenerate a full
JSON report against the two current pins.

Use the [VTC CUDA environment](../../README.md#artifact-evaluation).
The runner imports each pinned source tree directly and uses separate
FlagGems code and tuning caches. Run these commands from the repository root.

```bash
git submodule update --init -- flaggems-ref flaggems-vtc
python -m pip install -r benchmarks/flaggems/requirements.txt
python -m pytest -q benchmarks/flaggems/test_runner.py  # CPU only
python run-benchmark.py flaggems --list
python run-benchmark.py flaggems --op swiglu --check-only
python run-benchmark.py flaggems --op all --config dense --kernel-only --output /tmp/fg-dense.json
python run-benchmark.py flaggems --op all --check-only --seed 42 --output /tmp/fg-check.json
python run-benchmark.py flaggems --op swiglu --config dense --dtype fp16 --replays 7
python run-benchmark.py flaggems --op glu_jvp --op glu_backward_jvp --replays 7
```

Validation used CPython 3.13.13, PyTorch 2.12.0a0+git0d62256, CUDA 12.9,
Triton 3.9.0+git5155a9a3, [VTC 0.1.0.dev32](https://github.com/EnzymeAD/vtc/tree/4285e412ddd5d7c96813331fc5f243e957b9c423)
and enzyme-ad 0.0.10+vtc.0ad2f3d54.716ea82b7 on an RTX 5090.
Set both `TRITON_PTXAS_PATH` and `TRITON_PTXAS_BLACKWELL_PATH` to
your CUDA 12.9 ptxas if the system default cannot assemble for Blackwell.
Keep PyTorch, Triton and VTC fixed for both workers. The extra packages
in requirements.txt are the versions used for in-place imports and tests.
Installing FlagGems would introduce a second copy of the operators.

### Workloads and checks

* Supply multiple names after `--op` or repeat the flag to choose a subset. The default is `swiglu`. Use
  `--config tail` (default, based on 67 × 73) or `--config dense`
  (based on 512 × 1024), `--dtype fp32`, `fp16`, `bf16` or `fp64`.
  The default is FP32. The native Hadamard kernels, scaled_softmax,
  `flash_*`, `median_*_half`, median_sort, square_half, sdpa_wide, vdot_staged and std_mean_full_half use FP16 to exercise their intended dispatch.
  Names ending in `_double` use FP64, including cuDNN-compatible
  and sparse matrix cases. The CLI lists the available names.
  Use `put_bfloat` to exercise staged BF16 accumulation in place of `put_add`.
  Use `index_add_bfloat` for the staged form of `index_add_dense`.
  Use `python benchmarks/flaggems/precision_issues.py` to inspect low-precision
  sinc separately. The reference misses the numerical bounds there.
  Use the same script with `--op bce_logits_both` for the excluded
  BF16 tail. The dense BF16 case stays in the paired set.
  For `logsumexp_wide`, both reduced-precision reference gradients
  fail in both profiles. Diagnose with
  `python benchmarks/flaggems/precision_issues.py --op logsumexp_wide`.
  Its FP32 comparison stays enabled.
  An explicit `--op all --dtype fp32` reports these exclusions in the
  JSON `skipped` field. A low-precision run likewise skips FP32-only
  launch paths such as linear_gemv and the interleaved FP32 components
  in ger_complex, cross_complex and mul_complex. Explicitly requesting an incompatible pair errors.
  Actual dimensions and active arguments are recorded for each case.
  The dense FP16 std_mean_full_half case scales both upstream seeds
  by 32 before evaluating either checkout or the FP64 reference. Without
  scaling, the FP16 rounding floor alone exceeds the L2 bound. Every
  backward record includes `cotangent_scale`, normally 1.
  `instance_eval` compares against the frozen fixed-statistics batch
  gradient. Its original instance counterpart applies training terms in
  evaluation. See [the reproducer](reference_issues.py).
  The generic Cartesian product uses FP64 atomics in both FP32 runs.
  See [the cancellation probe](cartesian_precision.py) for the native scatter.
  Both multi-margin comparisons issue the original handwritten kernel
  with one warp. The default multi-warp launch can overwrite the target
  gradient with zero. See the [repeated comparison](margin_store_probe.py).
  The hopper_mul cases exercise the CUDA module explicitly. The frozen
  mul backward needs explicit constexpr tuples at launch on this build.
  See [the compatibility notes](TRACKING.md#vector-products-and-multiplication).
* Separate processes reset the seed per case and fingerprint the inputs
  and nonuniform cotangents or directions, including strides and dtypes.
  Check each primal and every derivative against CPU FP64 PyTorch autograd
  or torch.func.jvp. Compare discrete outputs, including indices, exactly
  in their original dtype. Repeat with zero and original seeds and check for
  mutation. Require matching inputs, outputs' shapes and types, software and GPU.
* The relative L2 and maximum absolute error divided by the peak absolute
  reference are bounded by (1e-11, 1e-10) for FP64, (3e-6, 1e-5) for
  FP32, (2e-3, 5e-3) for FP16
  and (8e-3, 1.6e-2) for BF16. A failure on either checkout is reported
  independently and causes a nonzero exit. No ratio is produced for that case.
* Verify the actual specialization names against [the ledger](integrations.csv).
  The two workers must launch the stated primal and the declared handwritten
  or generated kernels. Generated pointwise ranks are specializations of the
  same scalar function. The launch log records the exact ranks and grids.
* The default report is JSON in `results/flaggems`. Pass `--output` to
  retain independent runs. Reports include checkout revisions, dirty flags,
  hardware and software versions, input hashes, errors, kernel names, grids,
  scalar arguments, registers, spills, scratch, shared memory and cubin hashes.

### Timing scopes

Use `--kernel-only` to time the Triton launches in the derivative list.
The runner matches their names, order and multiplicity against the GPU
trace. It records each launch's median per trial in `launch_runs_us` and
its position in `event_indices`. The `backward_kernels` time is the median
of the summed derivative kernel durations per replay. This excludes host
setup, gradient initialization, copies outside the derivative, preprocessing,
primal replay and postprocessing. Keep cases with extra required work
separate from the one-to-one comparisons in `validation.csv`. These
diagnostic sums omit work that affects the complete operator time.
For joint comparisons `forward_backward_kernels` and `forward_jvp_kernels`
include all Triton launches in `joint` on each side. No operator-level
time is reported in this mode. Omit the flag for the original scopes below.

The runner compiles and autotunes before observing steady-state launches.
It checks the observed Triton launch count and generated derivative name.
By default it captures a CUDA graph, warms it, profiles three trials (31 replays each
by default), trims the outer quarters and records trial medians in microseconds.
The ratio is median VTC time divided by median handwritten time.
A replay must still produce correct results. A short CUDA spin marker precedes each batch outside the measured replays.
The runner discards an entire profiler capture if it lacks the marker,
contains no subsequent CUDA events or the count is not divisible
by the number of replays. It records these attempts in `discarded_captures`
and requires three complete captures within six attempts. If this fails,
a fresh process repeats the whole case once, including correctness checks,
and records the original failure under `discarded_worker`. A change in the
event sequence between complete replays is fatal. Durations do not affect
which traces are accepted.

* `kernel` isolates a single Triton computation on each side by name.
  `backward` spans all device work in the backward graph, including gradient
  initialization, copies and reductions. Forward execution is outside the graph.
  For mm_syrk the transpose view also contributes to the gradient.
  For half-precision baddbmm autograd reduces the expanded bias. Both
  cases suppress the isolated kernel timing because it omits required work.
* `backward_gpu` is the sum of GPU event durations in an eager backward.
  Both arms use this scope for `diag_embed`, `diag_embed_view`, `as_strided_scatter` and
  `logsumexp_multi`, where
  one backward copies shape metadata from pageable host memory
  and cannot be graphed. This includes GPU copies and excludes host gaps.
  Masked selection also uses this scope because the original length check
  reads a count on the host. The staged matrix exponential reads integer
  exponents to establish the number of squarings.
  Check `timing_mode` in the results before comparing across cases.
* `special_gammainc` has a diagonal Jacobian with respect to its only
  active input. VTC uses one forward-mode launch for its pullback. The
  generated result records `diagonal_jvp=true` and includes the entire
  launch in the backward time. Historical runs used combined reverse.
* `forward_backward` measures the primal and a seeded VJP together.
  Both workers start with the same inputs. This scope includes all
  device work, including gradient initialization, logit normalization,
  scaling of the cuDNN-style raw gradient, and any replay. With
  `ctc_rolling` and `ctc_full` the frozen side uses its training primal
  to supply the full alignment history needed by its manual backward.
  The VTC arm differentiates the two-row primal directly. See `joint`
  for the exact ordered list of Triton launches. No kernel-only ratio
  is reported for these comparisons.
* `forward_jvp` measures both value and tangent. FlagGems computes the value
  before its JVP consumes it. VTC computes both in one launch. These are
  multi-launch comparisons without a single-kernel ratio. The higher-order
  case uses the upstream GLU backward kernel as its primal.
* The profiler requires CUDA activity tracing. Run timing on an otherwise
  idle GPU. Smoke tests during integration verify the protocol only.

### Compare two kernel-only runs

Keep the reference pin, shapes, dtype, seed, GPU and replay count the same.
Generate reports on both revisions with the first command. Supply the files
for each revision to the second command. Each selection can include both
profiles or repeated independent runs.

```sh
python run-benchmark.py flaggems --op swiglu --kernel-only --config dense --output swiglu.json
python benchmarks/flaggems/compare_runs.py --before before/swiglu.json --after after/swiglu.json --csv changes.csv
```

The CSV orders cases by microseconds saved in VTC. The speedup is the median
VTC time before the change divided by the median VTC time after it. A value
above one means the generated kernel got faster. The two ratios to handwritten
code are listed separately because independent autotuning can change the
reference time. Reports with skipped or unpaired cases, dirty submodules,
mismatched inputs, or inconsistent timing scopes fail the comparison.
Summaries give each named case equal weight within its profile and scope.

To run upstream tests directly from the fork, use its `src` as PYTHONPATH
and isolate the code cache from the reference checkout.

```bash
(cd flaggems-vtc && PYTHONPATH="$PWD/src" FLAGGEMS_CACHE_DIR="$(mktemp -d)" \
  python -m pytest -q --quick tests/test_{swiglu,geglu,reglu,glu,glu_jvp,glu_backward_jvp}.py)
python benchmarks/flaggems/inventory.py --jobs 4
```

### Householder checks

The runner builds the packed reflectors on CPU. The upstream test suite
uses GPU QR as well, which needs matching cuSOLVER, cuBLAS, cuSPARSE
and nvJitLink libraries from the same CUDA installation. The verifier
checks the setup launches on each side separately, including zeroing in
the original implementation. The complete backward includes setup on both
sides. The isolated kernel ratio excludes it from both sides.

### Recurrent calls

Tanh RNN comparisons set the Triton FP32 dot default to IEEE within each
case, scoped to both workers. Explicit dot precision still takes precedence.
The report includes `software.triton_fp32_default`. See the tracking
document for the original TF32 accuracy and the smaller host-selectable
tiles used for paired dot and split comparisons. Both sequence and final
state are differentiated, including for the single packed step.

### FlashAttention

For an isolated backward use `--op flash_dense`, `--op flash_packed`
or `--op flash_split_stage`. For a two-stage primal use
`--op flash_split`. Its full VJP includes one recomputation of the
split buffers. All four default to FP16. Packed comparisons use the
frozen per-sequence primal to construct the saved state before the
timed handwritten packed kernels because this Triton release removed
block pointers. [The inventory](TRACKING.md#flashattention) gives the
layouts, launch ordering, causal alignment and original primal defects.

### Explicit NVIDIA dispatch

The NVIDIA and Hopper cases name the implementation directly. For
`hopper_sqrt` the runner imports FlagGems in dedicated workers with
`ARCH=9` so LibTuner reads the original Hopper configurations.
`software.flaggems_arch` records the selector. The device field always
identifies the physical GPU. The frozen exact NVIDIA GELU requires FP32
for the paired profile. To reproduce its low-precision libdevice
failure see [the NVIDIA notes](TRACKING.md#explicit-nvidia-specializations).

### Manual pullbacks expressed as ATen calls

Some frozen autograd nodes call arithmetic primitives instead of a
dedicated backward JIT. Each worker enters the same narrow
`flag_gems.use_gems` scope around the evaluation. The exact list is
`software.flaggems_ops`. It is empty for all cases without this registration.
The launch verifier checks the complete ordered sequence, including
duplicates. The FP64 reference stays on CPU.

For interpolation compare the full `backward`. For subtraction,
`sub` and `sub_st` report both the kernel and the complete VJP.
`sub_ts` reports `forward_backward`, since its original gradient is only
a view. The complex subtraction cases report `backward_gpu` because
the frozen scalar multiply copies from pageable CPU memory.
