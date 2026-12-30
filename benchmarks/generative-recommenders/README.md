# Generative Recommenders

The [tracker](TRACKING.md) accounts for all 89 frozen upstream Triton
definitions. The runner covers 34 paired definitions and two additional
AD checks across 128 configurations. The [correctness results](TRACKING.md#correctness-results)
include the strict mixed-precision failures and the independent FP64 checks.
The [original FP32 validation report](VALIDATION.md) lists per-operator errors,
scratch memory and the exact commits used for the full replay checks.

The [dev38 validation](VALIDATION-dev38.md) covers all 128 FP32 cases.
The runner times kernel execution and excludes caller initialization.
The [weighted LayerNorm results](performance.md#weighted-layernorm-without-caller-setup)
show the difference between kernel timings and the full graph times in
the earlier caller study.

The [split results](split-performance.md) cover all eight split kernels
and 63 matched backward comparisons. They include a controlled
[atomic versus store experiment](split-performance.md#separating-atomics-from-tile-size)
and [commands for the split suite](split-performance.md#reproduction).

## Setup

From the repository root, use CUDA PyTorch, NumPy and the [pinned VTC
environment](../../README.md#artifact-evaluation). Leave the two checkouts
uninstalled. The runner imports one checkout per child process.
The local [requirements](requirements.txt) extend the VTC pin with
the exact Triton build and the library's Python dependencies. With VTC and
Triton already installed, the remaining packages are `numpy==2.4.6`,
`gin-config==0.5.0` and `einops==0.8.2`. The complete suite needs TMA
and FP8 support. On other GPUs, select individual operators from `--list`.
See the [assembler check](TRACKING.md#upstream-environment) if the driver
fails while loading the first kernel.

```sh
git submodule update --init -- generative-recommenders-ref generative-recommenders-vtc
# Required on the validation host with driver 575 and CUDA 12.9.
export TRITON_PTXAS_PATH=/usr/local/cuda-12.9/bin/ptxas
# Optional. Reuse Triton's selected configurations across processes.
export TRITON_CACHE_AUTOTUNING=1
python run-benchmark.py generative-recommenders --list
python run-benchmark.py generative-recommenders --op jagged-reverse --check-only
python run-benchmark.py generative-recommenders --op jagged-reverse
python run-benchmark.py generative-recommenders --op broadcast-add --mode step
python run-benchmark.py generative-recommenders --op all --config all --check-only \
    --output results/generative-recommenders/all-check.json
python benchmarks/generative-recommenders/summarize.py --require-suite \
    results/generative-recommenders/all-check.json
```

The `single` entries have a single handwritten Triton backward launch.
For `multi` entries the handwritten derivative uses multiple launches
or PyTorch operations. The `check` entries `swiglu` and `fp8-row-scale`
have forward-only references. The latter differentiates the continuous
scale and leaves the discrete bytes passive. Use `--check-only` for both.
Timed `--op all` explicitly skips them.
The full-precision FP8 training surrogate has its own contract label.
The `dormant-grid-vjp` case launches the otherwise unused persistent
attention definition on both sides and uses the ordinary attention
backward as its reference. Keep it separate from production dispatches.

Repeat `--op` or select a variant with `--config`. The first listed variant
is the default. Use `--seed`, `--dtype`, `--repetitions` and `--output PATH`
for independent runs. JSON defaults to `results/generative-recommenders/`.
Use an idle GPU for performance claims. A cold jagged BMM check can take
tens of minutes. Upstream enumerates 48 primal tiles and 288 backward
reduction tiles per new tuning key. The one-time searches are left enabled.

The summary command prints a Markdown table of FP64 errors and generated
scratch sizes. A release summary verifies the full case list, the worker
revisions against both gitlinks and the cleanliness of the checkouts and
identified editable builds. Omit `--require-suite` for subsets or local changes. To
check the inventory, checkout compatibility, pairing and reporting logic
without launching a GPU kernel, run the following.

```sh
python -m unittest discover -s benchmarks/generative-recommenders
```

## Measurement

Every run checks each output and active gradient against CPU FP64 PyTorch
autograd. The first backward, a zero seed and another nonuniform backward
exercise tuning, accumulation and seed preservation. Each process fingerprints
the inputs and cotangents, checks for mutation and records the warmed Triton
launches. A missing VTC launch or mismatched shape, seed, device or software
stack fails the comparison. The mixed-precision cases use the dtype of
each result to set its threshold. In particular, FP32 table gradients
retain FP32 limits even with BF16 sequence inputs.

| Result | Relative L2 limit | Relative infinity norm limit |
|---|---:|---:|
| FP32 | 1e-5 | 3e-5 |
| FP16 | 0.002 | 0.005 |
| BF16 | 0.008 | 0.016 |
| Permutations and E4M3FN codes | 0 | 0 |

Both norms divide the error norm by the matching reference norm, floored
at 1e-30. FP8 codes also have a byte comparison, including signed zeros.
A zero cotangent must yield exact zeros. In `--check-only` mode, finite
numerical failures are retained for both workers under `validation_failures`
and the process exits with status 1. Nonfinite values, shape errors,
mutations and unexpected launches raise immediately. A timing run aborts
on a failed check. For example the [position reduction](TRACKING.md#position-embeddings)
in the frozen implementation fails with `--op position --dtype bfloat16 --check-only`
while the VTC worker passes. The strict FP64 byte check also flags
[E4M3FN rounding boundaries](TRACKING.md#fp8-side-outputs-and-training-precision)
on both arms in some BF16 and FP16 row quantization and gated output cases.

For an untimed check of both measurement paths, run
`python run-benchmark.py generative-recommenders --op all --config all --check-replays`.
This implies `--check-only` and verifies three backward and three full-step
replays against FP64 for each paired case. The per-arm `replays` field
records the count and backend. The two forward-only definitions keep their
regular mathematical checks.

The default times the backward after a real forward. The ratio is VTC
time divided by handwritten time. Lower is faster.

| Scope | Device events timed per replay |
|---|---|
| `kernel` | One backward kernel on each side |
| `backward_kernels` | All handwritten derivative launches versus one generated reverse |
| `step_kernels` | Registered Triton forward launches, including the RNG kernel if present, plus the derivative launches |

Each replay executes the entire caller. The caller still prepares zeroed
gradient buffers before every launch that requires them. The runner times
only the verified kernel events on each side. This excludes caller fills,
seed copies, casts, synchronization and gaps between kernels. It also
excludes the two preparatory sorts in the handwritten `position` forward.
Any work inside a kernel counts. For the four addmm variants with an ATen backward,
the reference uses the complete reduction and GEMM event sequence,
including library-internal work. Those references allocate no gradient
buffers that the caller has to initialize.

The JSON records the full event order in `events` and the zero-based
positions included in the time in `timed_event_indices`. The runner
checks names and multiplicity against the warmed Triton launches, sums
durations within each replay, then takes the median of three trial medians.
Each trial has five warmups and 17 measured replays by default. For CUDA
graphs the profiler starts before the last warmup. Its launch ID separates
it from measured replays if CUPTI misses the first event at startup.
A missing launch or inconsistent event sequence in the measured replays
invalidates the run. Compilation, tuning and the oracle run outside timing.

Both modes use a warmed CUDA graph (`cuda-graph-kernel-events`) except for
`helion-split --mode step`. Its forward reads two GPU offsets on the host,
so the runner profiles eager launches (`eager-kernel-events`) and counts
the same kernel events. Neither mode measures end-to-end latency.

The jagged tensor single-row cases select that route on all architectures.
Multirow cases use the explicit multirow API. Launch checks include the
source file because these names recur in two different modules.
`addmm-tma` calls the persistent descriptor API with warp specialization
off on SM90+ hardware supporting TMA. `aot-addmm` uses the AOT kernel's
explicit IEEE mode. The regular training default enables TF32. See the
[precision and dispatch notes](TRACKING.md#dense-addmm).

These smoke commands cover single and multi-launch derivatives, plus
graph and eager execution of forward and backward together.

```sh
python run-benchmark.py generative-recommenders --op jagged-reverse \
    --op weighted-layer-norm --op hstu-attention --repetitions 7
python run-benchmark.py generative-recommenders --mode step --op jagged-reverse \
    --op helion-split --repetitions 7
```

## Comparing two revisions

Use clean benchmark and submodule checkouts with the same frozen
reference, software stack, case selection and timing settings. Save
an equal number of reports per case to two separate directories.
From the newer benchmark checkout run

```sh
python benchmarks/generative-recommenders/compare.py \
    --before before/*.json --after after/*.json > comparison.csv
```

The script verifies the pins, both paired arms, numerical checks,
input and cotangent fingerprints, layouts, scopes and trial medians.
It reports separate medians over complete runs. `speedup` is old
VTC time divided by new VTC time. `vtc_over_ref` is new VTC time
divided by the matching handwritten time. Check both reference
columns and the schedule and binary flags before attributing small
changes to the integration. A cubin hash can change with debug paths.
The `mode` column keeps forward-plus-backward timings separate.
The comparison rejects a mix of current and historical timers. Use
the same timing code on both revisions.

## Reproducing the validation environment

The [original validation](VALIDATION.md) used Python 3.13.13, CUDA 12.9, PyTorch
`2.12.0a0+git0d62256`, Triton `3.9.0+git5155a9a3`, VTC
`0.1.0.dev33` and `enzyme-ad==0.0.10+vtc.fae117104.716ea82b7`.
The optimized checkout uses the [suite pin](../../requirements.txt),
VTC `0.1.0.dev38` and `enzyme-ad==0.0.10+vtc.8541ed3ef.716ea82b7`.
The new jagged BMM uses the public FP32 gradient buffers for narrow
inputs. Use the original revisions linked in the validation report
when reproducing dev33 measurements.
Install `gin-config==0.5.0` and `einops==0.8.2` for the library imports.
JSON includes package versions, GPU UUID, driver, Python, revision IDs,
dirty flags, input and seed fingerprints, error norms and launch metadata.
It also records the benchmark's two gitlinks, the effective PTX assembler
version and SHA-256 and, when available, the direct-install wheel hashes
or editable Git revisions of Triton, VTC and Enzyme. The dirty flag
includes a submodule that has moved away from the recorded pin.
Each warmed Triton launch records the grid, constexpr arguments (including
selected tiles), warps, CTAs, stages, register count, spills, shared and
global scratch bytes and cubin hash. See the
[local memory note](TRACKING.md#local-memory-and-scratch) for the units
of the NVIDIA `spills` field. The VTC fields `vtc_unused_args`,
`vtc_unused_outputs` and `vtc_readonly_seeds` record unused argument
indices, elided primal destinations and output seeds the compiler proved
read-only. A read-only seed can still need a
copy for alignment, layout or aliasing. See `comparisons[].vtc_over_handwritten`
for ratios by scope and `ref.rows` or `vtc.rows` for the raw trial medians.
Each process checks the full API outputs and only the input gradients
requested by the case. Some upstream APIs always compute all gradients
internally, including in a weight-only or value-only case.

The default validation dtype is FP32. The FP8 LayerNorm and HSTU
cases also check the encoded bytes and scales alongside the active
training result. For `fp8-addmm-surrogate`, forward uses packed inputs
and backward differentiates the full-precision product as specified by
the upstream training wrapper. Results carry a separate contract label.

### Upstream tests

The runner needs no FBGEMM installation. Some upstream PyTorch oracles
require FBGEMM operators. In a separate environment with the same VTC
and Triton, we used the `torch==2.11.0+cu129` and
`fbgemm-gpu==1.6.0+cu129` wheels from the PyTorch cu129 index. Install
those two wheels with `--no-deps` in an otherwise complete CUDA environment
to keep Triton 3.9. Our CUDA 12.9 libraries included cuDNN 9.17.1.4,
cuSPARSELt 0.7.1, NVSHMEM 3.4.5 and NCCL 2.32.7. FBGEMM reports a missing
compatibility-table entry for this pair. The cumsum and jagged round-trip
checks and upstream numerical tests ran with the registered operators.

We used `pytest==9.0.3`, `hypothesis==6.152.9`, `parameterized==0.9.0`
and `click==8.3.1`. The following commands run from the benchmark root
in the main VTC environment.

```sh
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTEST_PLUGINS=_hypothesis_pytestplugin
export PYTEST_ADDOPTS="-p no:cacheprovider --disable-warnings --hypothesis-seed=42"
(
  cd generative-recommenders-vtc
  tests=generative_recommenders/ops/tests
  python -m pytest -q "$tests"/vtc_*_test.py
  python -m pytest -q "$tests/layer_norm_test.py" "$tests/rms_norm_test.py" \
    "$tests/mm_test.py" "$tests/fp8_test.py" "$tests/fake_signature_test.py" \
    "$tests/hstu_compute_test.py::HSTUComputeTest::test_layer_norm_mul_dropout_fwd_bias_check" \
    -k 'not large_tensor and not emit_amd'
)
```

In the FBGEMM environment use the same exports. Import FBGEMM before
test discovery to register its CUDA operators. The longer groups sample
up to 1,350 upstream attention, cache and preprocessing examples, plus
the STU integration tests. Their original tuning searches can take
hours on a cold cache. The [fixed cases](TRACKING.md#hstu-attention)
exercise training, cached inference and packed TMA on a smaller set.

```sh
(
  cd generative-recommenders-vtc
  tests=generative_recommenders/ops/tests
  run_upstream_tests() {
    python -c 'import fbgemm_gpu, pytest, sys; sys.exit(pytest.main(sys.argv[1:]))' -q "$@"
  }
  run_upstream_tests "$tests/jagged_multirow_test.py" "$tests/jagged_helion_test.py" \
    "$tests/jagged_tensors_test.py" "$tests/position_test.py" -k 'not large_tensor and not emit_amd'
  run_upstream_tests "$tests/triton_fake_trace_test.py" "$tests/hstu_ultra_test.py" \
    "$tests/hstu_preprocess_bwd_test.py"
  run_upstream_tests "$tests/hstu_attention_test.py::HSTUAttentionTest::test_attn_triton" \
    "$tests/hstu_attention_test.py::HSTUAttentionTest::test_delta_attn_triton"
  run_upstream_tests "$tests/hstu_attention_tma_test.py::HSTUAttentionTmaTest::test_attn_triton_tma" \
    "$tests/hstu_attention_tma_test.py::HSTUAttentionTmaTest::test_delta_attn_triton_tma"
  run_upstream_tests "$tests/hstu_attention_test.py::HSTUAttentionTest::test_cache" \
    "$tests/hstu_attention_tma_test.py::HSTUAttentionTmaTest::test_cache_tma"
  run_upstream_tests "$tests/hstu_compute_test.py::HSTUComputeTest::test_preprocess_and_attention"
  run_upstream_tests generative_recommenders/modules/tests/stu_test.py
)
```

The two upstream normalization storage tests passed when run separately
on a free GPU in the primary environment. Peak allocated memory was 21 GiB.

```sh
(
  cd generative-recommenders-vtc
  tests=generative_recommenders/ops/tests
  python -m pytest -q "$tests/rms_norm_test.py::LayerNormTest::test_large_tensors"
  python -m pytest -q "$tests/layer_norm_test.py::LayerNormTest::test_large_tensors"
)
```

The [position](TRACKING.md#position-embeddings) and
[jagged BMM](TRACKING.md#jagged-matrix-multiplication) storage tests ran
separately in the FBGEMM environment. Both compare large tensors in row
ranges using the original tolerances. We used expandable segments for
the large BMM assertion.

```sh
(
  cd generative-recommenders-vtc
  python -c 'import fbgemm_gpu, pytest, sys; sys.exit(pytest.main(sys.argv[1:]))' -q \
    generative_recommenders/ops/tests/position_test.py
  PYTORCH_ALLOC_CONF=expandable_segments:True python -c \
    'import fbgemm_gpu, pytest, sys; sys.exit(pytest.main(sys.argv[1:]))' -q \
    generative_recommenders/ops/tests/jagged_tensors_test.py::JaggedTensorsTest::test_jagged_dense_bmm_broadcast_add_triton_large_tensor
)
```

We also verified the AOT wrappers with
`python -m pytest -q generative_recommenders/tests/test_triton_aot_torch_package.py`
from the fork root.

### Complete module tests

From the benchmark root, run these tests in the FBGEMM environment. The
HSTU Ultra case checks the output and input gradient of a complete layer
and includes a separate FP8 projection test. The DLRM-HSTU tests compare
the model's static and default execution. Only that group needs the
[optional TorchRec packages](repros/torchrec-requirements.txt).

```sh
(
  cd generative-recommenders-vtc
  modules=generative_recommenders/modules/tests
  run_module_tests() {
    python -c 'import fbgemm_gpu, pytest, sys; sys.exit(pytest.main(sys.argv[1:]))' -q -v -s "$@"
  }
  run_module_tests "$modules/test_hstu_ultra.py"
  run_module_tests "$modules/dynamic_stu_test.py"
  python -m pip install --no-deps -r ../benchmarks/generative-recommenders/repros/torchrec-requirements.txt
  run_module_tests "$modules/dlrm_hstu_test.py"
)
```

### Storage tests above device capacity

[managed.py](repros/managed.py) is an optional correctness helper for
Linux CUDA hosts that support managed memory oversubscription. It builds
a temporary allocator using `c++` and the CUDA toolkit at `CUDA_HOME`.
A PyTorch memory pool uses `cudaMallocManaged` for the test process.
Autograd runs on the calling thread to keep the backward in that pool.
This allows the driver to page tensors to host RAM. Use ordinary pytest
on a sufficiently large GPU. Keep the helper out of all timing runs.

The [eight full packing checks](TRACKING.md#jagged-tensor-api) use
the primary environment. For the upstream storage cases below, use
the FBGEMM environment and one process per test.

```sh
(
  cd generative-recommenders-vtc
  export CUDA_HOME=/usr/local/cuda-12.9
  helper=../benchmarks/generative-recommenders/repros/managed.py
  tests=generative_recommenders/ops/tests
  python "$helper" --pytest -x -v "$tests/jagged_tensors_test.py::JaggedTensorsTest::test_concat_2D_jagged_large_tensor"
  python "$helper" --pytest -x -v -s "$tests/hstu_compute_test.py::HSTUComputeTest::test_long_sequences_compute_output"
  python "$helper" --pytest -x -v -s "$tests/hstu_attention_test.py::HSTUAttentionTest::test_attn_triton_long_seqs"
  python "$helper" --pytest -x -v -s "$tests/hstu_attention_tma_test.py::HSTUAttentionTmaTest::test_attn_triton_long_seqs_tma"
)
```

We also ran the exact position and BMM storage test sources at the
reference pin against the fork. Copying only the two original test
files outside both checkouts keeps the fork first on the import path.

```sh
(
  cd generative-recommenders-vtc
  export CUDA_HOME=/usr/local/cuda-12.9
  helper=../benchmarks/generative-recommenders/repros/managed.py
  tests=../generative-recommenders-ref/generative_recommenders/ops/tests
  original=$(mktemp -d)
  cp "$tests/position_test.py" "$tests/jagged_tensors_test.py" "$original/"
  python "$helper" --pytest -x -v -s --import-mode=importlib \
    "$original/position_test.py::PositionEmbeddingsTest::test_add_timestamp_positional_embeddings_triton_large_tensor"
  python "$helper" --pytest -x -v -s --import-mode=importlib \
    "$original/jagged_tensors_test.py::JaggedTensorsTest::test_jagged_dense_bmm_broadcast_add_triton_large_tensor"
)
```

The [tracker](TRACKING.md#upstream-checks) lists the remaining
hardware and numerical coverage gaps. The
[HSTU projection investigation](TRACKING.md#fused-normalization-gating-and-dropout)
includes the separately run, failing upstream assertion, all 96 input
combinations and the independent gradient comparison.

### Reference compatibility

Triton 3.9 removed `tl.make_block_ptr`. For affected reference cases,
the worker verifies source and result hashes for each required
[compatibility patch](compat/) in a temporary directory. Only those
verified modules are imported from the content-addressed directory under
`results/generative-recommenders/reference-ports/`. All other imports come
from the pinned submodule. This keeps the source paths in Triton's cache
keys stable when the selection of operators changes. The patches spell
out pointer arithmetic, boundary masks
and zero padding. The explicit TMA addmm case also spells out the identity
when its unavailable epilogue helper would produce just one subtile.
Both arms separate TMA addmm [tuning entries](TRACKING.md#persistent-gemm-investigation)
by bias layout and descriptor dtypes to avoid reusing a tile that
exceeds the device shared-memory limit. All tuning candidates, hooks
and handwritten derivative arithmetic are preserved. The worker announces the port and records the hashes
under `compatibility_ports`. No checkout or compiler is patched in place.
To inspect the source used for these upstream tests, from the benchmark root run

```sh
tmp=$(mktemp -d)
python benchmarks/generative-recommenders/compat.py "$tmp"
(cd "$tmp" && python -m pytest -q --hypothesis-seed=42 \
  generative_recommenders/ops/tests/layer_norm_test.py::LayerNormTest::test_ln)
```
