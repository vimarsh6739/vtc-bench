# NeMo Speech

Use the [vtc-bench CUDA and VTC setup](../../README.md#artifact-evaluation)
in an isolated environment with the two pinned submodules. The runner
imports source files directly, without initializing NeMo models or
installing either tree. See [the inventory](TRACKING.md) for the mapping
from operator to kernel and the exact scope of each comparison.
See [compiler measurements](performance.md) for the 58-case dev35
control, the compiler changes through dev38 and the reproduction commands.
The [initial validation report](VALIDATION.md) covers the original 53 paired cases,
two reference discrepancies and two timing smoke tests. See
[NeMo correctness tests](UPSTREAM.md) for the larger ASR dependencies
and exact test selection.

```sh
git submodule update --init -- nemo-ref nemo-vtc
python -m pip install -r benchmarks/nemo/requirements.txt
python run-benchmark.py nemo --list
python run-benchmark.py nemo --op rnnt-kl --check-only
python run-benchmark.py nemo --op rnnt-kl --phase both
python run-benchmark.py nemo --op all --config all --check-only
python -m unittest discover -s benchmarks/nemo
```

The default is the first configuration listed for each operator.
For example, `python run-benchmark.py nemo --op rnnt-joint` measures the
atomic backward. `--op rnnt-logprobs --config blank-only` selects a
zero-width transcript. Both projections include this case too. Use
`--config NAME` to select one configuration, `--seed N` to change the
CPU inputs and cotangents and `--output-dir PATH` to keep runs separate.
Each arm starts in its own spawned process. The two must agree on the
input and cotangent digest, tensor layouts, options, device, package
versions and output shape/dtype signatures. Each process verifies its
actual Triton launches and its NeMo source paths. The VTC arm requires
a generated reverse of the listed primal.

Both arms check the initial dispatch, warmed calls, zero cotangents and
reuse against independent FP64 PyTorch autograd computed on CPU. The
runner fails on input or seed mutation, nonfinite errors or a violation
of **either** relative L2 or relative maximum absolute error. Each error
is divided by the corresponding norm of that output or gradient with a
floor of 1e-30. [measurement.py](measurement.py) defines the precision
limits. JSON files under `results/nemo` record the errors, tolerances,
commits, signatures, launches, kernel hashes, register and spill counts
and timings. The matched signature includes the driver when available,
PyTorch matmul settings and SHA-256 digests of the VTC frontend, Triton,
the Enzyme extension and ptxas on the tested Linux build. A failed run
exits nonzero and records the exception. Median windows in the JSON are
zero-based and exclude the right endpoint.

The default phase measures backward alone on a retained graph.
`--phase forward-backward` includes a fresh forward, and `--phase both`
records both separately. Compilation and autotuning precede CUDA Graph
capture. After verifying one replay, the runner uses the PyTorch CUDA
profiler (requires CUPTI) to time three groups of 59 replays with five
warmups each. Like Liger, each profile starts with 32 short CUDA spin
kernels. Kineto can omit leading events when switching graphs. At least
one marker must be visible before the graph, and all marker events are
excluded from timings. Each run reports the median of the middle 17 samples.
The displayed ratio divides the median VTC time by the median original
time. A phase spans its first to last GPU event, including fills,
conversions and reductions. A kernel ratio is emitted only when both
arms have one Triton kernel in that phase. Timings exclude Python and
other host overhead. The runner checks the event order and the final
replayed values.

### Comparing repeated runs

Give each timed invocation a fresh output directory. Group directories
from the same revision and compiler under one name. For example, after
two runs each in the baseline and candidate checkouts, use

```sh
python benchmarks/nemo/summarize.py --series baseline results/b1 results/b2 \
    --series candidate results/c1 results/c2 > comparisons.csv
```

The CSV reports the median of paired VTC / NeMo ratios. The two time
columns are separate medians in microseconds. Standard error output
summarizes kernel and phase ratios separately. The script rejects
failed comparisons, dirty checkouts, different case sets or inputs,
different devices and changed measurement settings. Within a series,
Triton binaries and launch parameters must also match. Across series,
the compiler and the VTC caller can change. A change in source paths
may also affect CUBIN debug information. Keep the raw JSON for the
exact launch, environment, error and timing records.

Add `--events` to inspect the device work behind a phase ratio.

```sh
python benchmarks/nemo/summarize.py --events --series candidate results/c1 results/c2 > events.csv
```

The raw `event_runs_us` matrix has a row per replay group and a column
per position in `events`. The CSV takes the median across groups and
then across repeats. Each arm keeps its own event indices, even for
repeated kernel names. The report identifies recorded Triton launches,
CUDA copies and initialization via memset or PyTorch's fill kernel.
Other events retain their profiler names. Event times can overlap and
omit launch gaps. Use the enclosing phase measurement for total time.
Old reports without the matrix still support the default comparison.

### Device counters

The [Nsight probe](repro/counters.py) brackets one extra checked
backward after the ordinary correctness tests. It keeps profiling out
of the CUDA graph timing. Run each arm separately. Nsight Compute
2025.2.1 worked with the installed driver on the RTX 5090.

```bash
ncu_bin=/opt/nvidia/nsight-compute/2025.2.1/ncu
metrics=sm__inst_executed.sum,sm__inst_executed_pipe_tensor.sum
metrics+=,sm__warps_active.avg.pct_of_peak_sustained_active
metrics+=,sm__issue_active.avg.pct_of_peak_sustained_active
for action in local_op_ld local_op_st global_op_ld global_op_st global_op_red global_op_atom; do
  metrics+=",l1tex__t_sectors_pipe_lsu_mem_${action}.sum"
done
for arm in ref vtc; do
  "$ncu_bin" --target-processes application-only --profile-from-start off \
    --cache-control none --clock-control none --replay-mode kernel \
    --kernel-name-base function --kernel-name 'regex:^(revdiffe)?_[a-z0-9_]*kernel$' \
    --metrics "$metrics" --csv --page raw --log-file "$arm.csv" \
    python benchmarks/nemo/repro/counters.py "$arm" ctc/large-bf16 rnnt-joint/chunked \
    --output "$arm.json"
done
```

Pass `--suite /path/to/vtc-bench` to the Python probe to profile a
different pinned checkout. The JSON includes the kernel sequence,
grid, launch settings, CUBIN hashes, environment and input digest.
Match the two profiles against independent unprofiled timings from
the same checkout and environment. Pass the common file prefix of
the Nsight CSV and probe JSON and a directory of paired timings.

```sh
python run-benchmark.py nemo --op ctc --config large-bf16 --phase backward --output-dir results/counters
python run-benchmark.py nemo --op rnnt-joint --config chunked --phase backward --output-dir results/counters
python benchmarks/nemo/summarize_counters.py --series reference ref results/counters \
    --series generated vtc results/counters > counters.csv
```

The [counter report](summarize_counters.py) checks the input signature,
compiler, launch sequence and CUBIN hashes against the timed reports.
It uses the order, kernel names, grid and block sizes in the Nsight CSV
to attach the counts. The function filter can also capture PyTorch's
scatter kernel. The report excludes that kernel and rejects other
unexpected launches. A local-memory sector count measures requests
reaching L1TEX. Use the ordinary runner for elapsed times.

### Larger RNN-T grids

The log probability and KL comparisons each have `large-bf16` and
`large-fp32` cases. These use 3 × 127 × 33 rows of 1,025 classes
(12,573 programs) to exercise multiple waves and non-power-of-two
strides. The original tests use 264 programs. Use
`python run-benchmark.py nemo --op rnnt-kl --config large-bf16 --phase both`.
CTC has a `large-bf16` case with 375 packed rows, 257 classes and
up to 40 target labels. Its largest state vector spans 128 lanes. The
default suite now has 58 comparisons.

### Sensitivity to the seed

Both arms pass all 58 standard comparisons at seed 42. TF32 operand
truncation can move a first convolution output across the ReLU boundary
in `subsampling/tf32`. Both arms fail the FP64 check at seed 2027 on
the tested GPU. The [diagnostic](TRACKING.md#tf32-relu-boundary)
isolates the sign changes with the original tolerances.

### Reference diagnostics

`--list` also shows a separate set of known numerical discrepancies.
Run `python run-benchmark.py nemo --op all --config all --diagnostics`
or select a single diagnostic by operator and configuration. These use
the same checks, skip timing and intentionally return nonzero for the
frozen implementation on the recorded environment. The VTC arm must
still pass. See [the evidence](TRACKING.md) for the FP64 comparisons
and the isolated compiler reproducers.

### Autotuning

As in NeMo's GPU tests, convolution measurements default to the first
candidate of each original tuner. Use `--autotune` to enable the complete
independent searches. The fork itself retains native autotuning. Only
the comparison process selects a fixed candidate by default. The JSON
records the selected configurations, and tuned output filenames have a
`-tuned` suffix. For depthwise convolution the handwritten reverse is
two kernels and VTC launches one. Only the whole phase has a ratio.

The fused subsampling `fp32` and `causal` configurations use dyadic
inputs and cotangents with exactly representable TF32 products and
include preactivations of zero. Both use strict FP32 limits. Its
`tf32` configuration uses Gaussian FP32 tensors and NeMo's default
TF32 dot product. It uses the FP16 error limits because both formats
carry ten explicit mantissa bits. The CPU reference computes in FP64
on the actual inputs for every configuration.

For operations with a determinism guarantee the runner also checks
bitwise repeatability on GPU. `backward_peak_extra_bytes` measures
the increase in peak PyTorch CUDA memory allocated during a warmed,
eager backward, above the live allocations just before that call. It
includes returned gradients and temporary buffers, including scratch
when allocated through PyTorch. It excludes CUDA driver allocations.

The `rel-pos` cases include both positional factors, packed gaps and
empty sequences. They use zero dropout for the dense FP64 oracle.
NeMo's own tests separately reconstruct the exact dropout mask and
exercise graph replay. The handwritten backward has three Triton calls
plus GEMMs. The VTC arm has one generated call per query tile, plus
the GEMMs. The runner checks both launch sequences and compares full
backward phases. See [TRACKING.md](TRACKING.md) for the scheduling reason.

For `rnnt-joint`, select `--config atomic` for a single Triton kernel per
backward or `--config chunks` for the per-chunk kernels and the projection
GEMMs. A single chunk also includes GEMMs, so only atomic mode reports a
kernel ratio. In `packed`, the FP64 comparison checks the exact locations
of negative-infinity scores outside the pruned lattice. All gradients
must be finite. The `production` case uses the model's hidden and vocabulary
widths on a short batch. Fixed-tile runs use the first candidate except
for the plain FP32 chunked projection. That comparison keeps the second
tile on both arms. The first exceeded the SM120 shared-memory limit in
the dev35 reverse and now fits on dev38. See the
[resource probe and rationale](TRACKING.md#fused-rnn-t-vocabulary-projection).

`rnnt-joint-kl` also checks the KL score and uses a detached teacher
for each direction in the FP64 reference. `asymmetric` omits the reverse
KL term. Both schedules include the target and blank score cotangents
for both halves of the batch. The fork tests isolate the KL cotangent
and the individual score cotangents.
