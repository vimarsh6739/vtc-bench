# Mamba reverse kernels

Each comparison starts from **one Triton forward definition**. The
[tracking document](TRACKING.md) maps 12 training primals to upstream
reverse work and accounts for the remaining definitions. Multi-kernel
wrappers have separate tests in the fork. There are no handwritten
Triton JVPs in this revision. The [initial validation](VALIDATION.md)
lists the original checks. The [kernel timings](performance.md) cover
the optimized fork, its numerical checks and the extra saved tensors.

## Setup

Start at the root of vtc-bench with the [benchmark environment](../../README.md#artifact-evaluation).
Use a CUDA PyTorch installation, Triton and the matching VTC and Enzyme
wheels. Keep both Mamba checkouts uninstalled. The runner imports each
tree in a separate spawned process. The comparisons need neither a model
checkpoint nor the selective scan CUDA extension.

```sh
git submodule update --init -- mamba-ref mamba-vtc
python -m pip install -r benchmarks/mamba/requirements.txt
python -m unittest discover -s benchmarks/mamba
python run-benchmark.py mamba --list
python run-benchmark.py mamba --coverage
```

The coverage check scans all Python sources in the frozen checkout.
In the fork it checks the source file and function name of every
`vtc.autodiff` binding, verifies `fast_math=True` and compares the
remaining manual definitions with the inventory. It also verifies
the 203 non-private Python signatures, including constructors and
excluding JIT definitions. The worker launch trace independently
checks actual dispatch.

We used an RTX 5090, driver 575.57.08, CUDA 12.9, Python 3.13.13,
PyTorch `2.12.0a0+git0d62256`, Triton `3.9.0+git5155a9a3`,
VTC `0.1.0.dev35` and `enzyme-ad==0.0.10+vtc.315893296.716ea82b7`.
On this machine we exposed one GPU with `CUDA_VISIBLE_DEVICES` and
set `TRITON_PTXAS_PATH=/usr/local/cuda-12.9/bin/ptxas`. Use a device
with tensor memory accelerator support for Mamba-3 SISO. On this
host we used JAX and jaxlib 0.11.0 and isolated the CUDA and Triton
caches. Our environment also used the following settings.

```sh
export JAX_PLATFORMS=cpu XLA_PYTHON_CLIENT_PREALLOCATE=false
export MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export TRITON_PTXAS_PATH=/usr/local/cuda-12.9/bin/ptxas
```

The VTC source revision is
[9f3c7a7](https://github.com/EnzymeAD/vtc/commit/9f3c7a7a42b4f1248d115b84fbab195eb7f0dc9f).
The SHA256 of the Enzyme wheel used here is
`46a48ab1f980c7e9fe77dbf9df7a67ea240fd0e058b9ebc587c235080e4aaaad`.
The reports also hash the installed compiler libraries and assembler.

## Correctness

```sh
python run-benchmark.py mamba --op swiglu --check-only
python run-benchmark.py mamba --op chunk-state --config tail --dtype bf16 --seed 43 --check-only
python run-benchmark.py mamba --op all --check-only --report results/mamba-representative.json
python run-benchmark.py mamba --op all --config all --seed 43 --phase training --check-only --report results/mamba-training.json
python run-benchmark.py mamba --op all --config all --check-only --report results/mamba-all.json
for dtype in fp32 fp16 bf16; do
  python run-benchmark.py mamba --op all --config all --dtype "$dtype" --check-only \
    --report "results/mamba-$dtype.json"
  python run-benchmark.py mamba --op all --config all --dtype "$dtype" --check-only \
    --phase training --seed 43 --report "results/mamba-training-$dtype.json"
done
```

The first listed configuration represents each kernel. The default
seed is 42. Inputs are identical across arms. Every output gets a
nonuniform random cotangent from a separate generator seeded with
`seed + 1`. Both workers disable TF32 and independently check the
forward result and every active input gradient against CPU FP64
autograd. The Liger error limits apply to **each tensor**.

| Input precision | Relative L2 limit | Max error / max reference magnitude |
| --- | ---: | ---: |
| FP32 | 0.00001 | 0.00003 |
| FP16 | 0.003 | 0.008 |
| BF16 | 0.015 | 0.04 |

Workers also check zero cotangents, repeat the original pullback,
fingerprint inputs, seeds and saved tensors, and verify the exact
reverse launch names. Even with `--check-only`, both workers verify two
untimed replays of the same graph or eager step used for timing. This
checks accumulator initialization after graph capture. Each measured
training step must include exactly one forward
kernel. The generated arm must execute exactly one
`revdiffe<primal>` kernel. A failure on either arm produces a nonzero
exit status, with diagnostics in the report.

Default precision is FP32 except for SISO. `--op all --dtype ...`
records incompatible operators in the JSON `skipped` field. Requesting
an incompatible precision for one operator is an error.

* `siso` uses BF16 activations. The public API casts to BF16 and the
  upstream backward multiplies with BF16 saved states. The benchmark
  starts after the separate angle scan. `plain` has only an output
  seed. The other configurations add the terminal SSM, key and
  value states. `wide` uses the upstream 128×64 head dimensions and
  64-token chunks. `long` uses those dimensions with a full group of
  eight heads sharing Q/K over 2,345 tokens. Its angular inputs are
  already scanned and rounded. The test checks all 14 input gradients,
  the output and the three terminal states against FP64. Allow ample
  free GPU memory and time for cold compilation.
  The fork tests also check the raw FP32 VJP and the public composed API.
* `angle-dt` covers dense and packed scans. The separate
  [2,345-token stress test](TRACKING.md#long-angle-scan-at-the-2π-boundary)
  fails a raw forward check in both trees at the 2π boundary. It
  checks the terminal state and all three input gradients independently.
* `segsum` and `segsum-varlen` require FP32 in the paired runner.
  The handwritten consumer's exponential rejects FP16/BF16 inputs.
  Forward checks cover three raw log outputs. The reverse seeds apply
  to the exponentials, with the segment matrix transposed as in MIMO.
  An [independent tail check](TRACKING.md#dense-segment-sums-at-a-partial-chunk)
  isolates a read beyond the logical input length in the original dense forward.
* `bmm` activates only the second factor by default. `both` compares
  the two one-sided upstream launches with one generated pullback.
  For the large one-sided FP16 and BF16 cases, every candidate covers
  the whole reduction. It can write the requested dtype directly after
  the FP32 dot. Residual additions, private partial sums and wider output
  buffers keep the FP32 intermediate. The forward and saved tensors stay
  the same.
  An [additional causal check](TRACKING.md#causal-chunk-bmm)
  verifies the lower triangle, which the original docstring reverses.
  `chunk-scan` takes the CB product as an input and returns its
  cotangent. Neither arm includes the separate BMM backward.
  The [CUDA 12.9 assembler workaround](TRACKING.md#compiler-observations)
  remains on the history replay of gated FP16/BF16 scans and on the
  causal replay for state widths above 128. Smaller state tiles use
  native causal products. The generated reverse has its own nine tiles.
* `chunk-cumsum` seeds both the processed time steps and the log
  prefix. Upstream performs a separate reverse cumulative sum before
  calling its Triton kernel. That work is included in `gpu_step`.

### Saved tensors and work outside the measured kernels

* State passing reuses the output history when it preserves the FP32
  recurrence. Standalone FP16 and BF16 training saves an additional
  FP32 entering state for each chunk, four bytes per output element.
  Combined SSD reuses unrounded states when available.
* A gated scan keeps the accumulator before the gate in FP32. This adds
  two bytes per output element for FP16 and BF16. Standalone scans with
  chunks longer than 64 and state widths at most 128 also save the
  unscaled history product when gated or running in FP32. This costs
  four bytes per element. As of dev42 the same choice applies to
  ungated FP16 and BF16 inputs with 129–256 tokens per chunk, 65–128
  state elements and head width at least 64. Combined SSD recomputes
  that product.
* LayerNorm can reuse an unrounded residual sum. When equal-dtype inputs
  enter that sum with identical derivatives, the wrapper returns the
  same generated adjoint for each one. The normalization VJPs replicate
  the affine parameters across partial gradient rows. The final sum and
  the parameter copies are PyTorch work. The partial count follows the
  handwritten SM-based bounds, or one per row in deterministic mode.

Use `--phase training` to include the forward writes in `training_triton`.
Use `gpu_step` to inspect additional GPU work in the wrapper.

### Double input storage

Run the [supplemental diagnostic](TRACKING.md#double-input-storage)
once per checkout and operator. It uses the first configuration,
except for parallel LayerNorm and two-sided BMM. Chunk state widens
B, steps and log decays. Scan widens steps, log decays and D. SISO
widens Q/K biases and D. The other cases widen all FP32 inputs.
BMM widens just the first factor.

```sh
for arm in ref vtc; do
  for op in swiglu gated-norm layer-norm state-passing chunk-cumsum chunk-state \
            chunk-scan angle-dt segsum segsum-varlen siso; do
    python benchmarks/mamba/storage.py "$arm" "$op"
  done
done
python benchmarks/mamba/storage.py vtc bmm
```

On our GPU these controls exit with the original type or resource
errors or fail the strict FP64 comparison between FP32 norm replays.
Run each independently to reproduce the failures.

```sh
python benchmarks/mamba/storage.py ref bmm
for arm in ref vtc; do
  python benchmarks/mamba/storage.py "$arm" gated-norm --recompute
  for op in bmm chunk-state chunk-scan siso; do
    python benchmarks/mamba/storage.py "$arm" "$op" --wide
  done
done
```

## Timing

```sh
python run-benchmark.py mamba --op swiglu --report results/swiglu-backward.json
python run-benchmark.py mamba --op siso --phase training --report results/siso-training.json
python run-benchmark.py mamba --op segsum-varlen --report results/packed-backward.json
```

The default phase measures **backward only** with forward outputs
already resident. `--phase training` includes forward and backward.
The ratio for each scope is **VTC time divided by handwritten time**.

| Scope | Timed work |
| --- | --- |
| `gpu_step` | All device activity in the requested phase, including allocation initialization, reductions and type conversion |
| `backward_triton` | Sum of named reverse kernels, even in training mode |
| `forward_triton` | In training mode, the single forward kernel, including any writes to saved tensors |
| `training_triton` | In training mode, the forward and reverse kernels summed **within each replay** |

Use `backward_triton` for the derivative comparison. The two additional
kernel scopes in training mode show how saving an intermediate affects
the forward pass. None of these three scopes count PyTorch buffer setup,
gradient casts or post-kernel reductions.

Use `gpu_step` to compare different launch boundaries. These are sums
of GPU event durations and exclude host latency and idle gaps.
Compilation, autotuning, correctness checks and graph capture precede
steady-state timing. Each worker uses a warmed CUDA graph, except for
`segsum-varlen` where upstream mapping reads offsets back on the host and
both workers use eager replay. The measurement is the median of three
medians, each over the middle 17 of 29 replays. The final replay must
still pass the numerical checks.

For a pure Triton sweep, skip the two primals containing inline PTX.
To rank candidates by device kernel time, run the following command.

```sh
python run-benchmark.py mamba --op all --config all --no-inline-ptx --tune-kernels \
  --report results/mamba-kernel-tuning.json
```

`--tune-kernels` keeps each side's Triton configurations and keys, but
replaces the timing callback in both isolated workers. Each candidate
runs with its normal hooks and buffer resets. Only the named CUDA kernel
counts toward its score, using the middle 17 of 29 graph replays.
The worker bypasses Triton's on-disk timing cache and gives each named
case a fresh in-memory tuning cache. In particular, a tail can retune
even when the library key omits sequence length. Subsequent calls
within the case reuse the choice, including the measured replays.
`autotune_trials` records the measured candidates, including forward
kernels. Omit the option to reproduce the library timing policy and
normal reuse across cases within each arm.
Use `backward_triton` for the final comparison. The timer and validation
of the selected kernels are identical with and without the option.

Use `--large` for a second sweep with more parallel work. This also
selects the pure Triton subset. The two sizes have the same modes, FP64
equations, checks and measurement boundaries. Keep their reports separate.

| Operator | Larger inputs |
| --- | --- |
| SwiGLU and both norms | 2,048 rows. Layer norm widens to 1,024 columns. |
| BMM | Two batches of 1,024 tokens, two groups, K of 64 |
| State passing | Two batches, 16 chunks, eight heads, state dimension 4,096 |
| Chunk cumsum | Two batches of 999 tokens, 16 heads |
| Chunk state | Two batches of 1,024 or 999 tokens, four heads, two groups |
| Chunk scan | One batch of 1,024 tokens, four heads, two groups |
| Segment sums | 2,048 tokens, or 2,041 in the unaligned packed case |

Use `--mamba2` for a separate sweep of 17 operator configurations at
Mamba2 dimensions. The hidden width is 1,024 with expansion by two,
32 heads of width 64, a single group, state width 128 and eight chunks
of 256 tokens. Chunk state and cumsum also cover sequences 25 tokens
short of the last chunk boundary.
The sweep covers individual operators. It omits the small SwiGLU tail
and the Mamba3 operators. Do not combine its ratios with either table
of smaller shapes.

```sh
python run-benchmark.py mamba --mamba2 --op all --config all --dtype bf16 \
  --phase training --tune-kernels --report results/mamba2-bf16.json
```

BMM, chunk cumsum, chunk state and chunk scan use 128-token chunks.
Both scan and state use head and state dimensions of 64.

The default output is `results/mamba.json`. Use a separate `--report`
for each run. The JSON is updated atomically before every cold case.
The `status` field is `running`, `complete` or `failed`. An interrupted
report retains completed results and the `current` operation. A crashed
worker is replaced for subsequent cases. Failures still fail the run.
Reports include the invocation, revisions and dirty
flags, seeds, input hashes, shapes and strides, software and hardware
versions, per-tensor errors, kernel names and binary hashes, grid,
warps, registers, spills, shared memory, scratch, event lists, samples
in microseconds and paired ratios as applicable. The additional peak
allocation field covers PyTorch-managed memory during a warmed step.
CUDA driver memory for thread-local spills lies outside this statistic.

To rank the original gaps, repeat one workload per process and compare
its validated reports. The comparison uses the median across processes
for each arm, then divides VTC time by handwritten time. The minimum and
maximum are ratios from individual process pairs. A value below one
favors VTC. No setup kernels enter the comparison.

```sh
python benchmarks/compare_kernels.py --before results/before-*.json \
  --after results/after-*.json --csv results/backwards.csv
```

For `--phase training`, choose `--scope forward_triton`,
`--scope backward_triton` or `--scope training_triton` explicitly.
The training total uses the measured sums from individual replays.
Keep shapes, seeds, GPU, fusion settings and tuning policy fixed.

## Additional tests

```sh
export TRITON_F32_DEFAULT=ieee NVIDIA_TF32_OVERRIDE=0
(cd mamba-vtc && python -m pytest -q tests/ops/triton/test_vtc_*.py)
python benchmarks/mamba/compositions.py
for arm in ref vtc; do
  (cd "mamba-$arm" && python -m pytest -q tests/ops/triton/test_layernorm_gated.py)
  (cd "mamba-$arm" && python -m pytest -q tests/ops/triton/test_ssd.py)
  python benchmarks/mamba/upstream.py "$arm" mimo
  PYTORCH_NO_CUDA_MEMORY_CACHING=1 python benchmarks/mamba/upstream.py "$arm" step
  python benchmarks/mamba/bmm_causal.py "$arm"
  python benchmarks/mamba/angle_rounding.py "$arm"
  PYTORCH_NO_CUDA_MEMORY_CACHING=1 python benchmarks/mamba/upstream.py "$arm" siso \
    --memory-fraction 0.42 -k 'combined or prune or blackwell'
  python benchmarks/mamba/blackwell.py "$arm"
  (cd "mamba-$arm" && python -m pytest -q tests/modules/test_mamba3_varlen.py -k False)
  PYTORCH_NO_CUDA_MEMORY_CACHING=1 python benchmarks/mamba/siso_rounding.py "$arm"
  PYTORCH_NO_CUDA_MEMORY_CACHING=1 python benchmarks/mamba/siso_rounding.py "$arm" --packed
done
```

[The wrapper checks](compositions.py) run the fork's numerical tests
with a Triton launch observer. They check the set of forward and
generated reverse kernels in each configuration. A legacy backward
kernel would fail the test. See the
[decode notes](TRACKING.md#original-decode-and-helper-checks)
for the additional inference tests.

The [upstream discrepancies](TRACKING.md#upstream-discrepancies)
include a packed BF16 forward tolerance failure and a Blackwell test
that unpacks the batch tensor. Both pytest invocations fail on the
test machine, as does the standalone long angle scan diagnostic
on both pins. Each command is independent. The MIMO wrapper asserts the upstream Boolean results.
The SISO wrapper runs the original tests with saved autograd tensors
offloaded to CPU. Its optional memory fraction controls the PyTorch
allocator. The quadratic reference needs substantial host memory.

The optional [long-sequence diagnostic](siso_rounding.py) uses
sequence zero, head zero of the upstream batched and packed cases.
It checks the individual VJPs against FP64 using the actual interface values
and seeds. It also checks the composition and prints a control
in which only the angle path is cast to BF16. The diagnostic exits
nonzero on both pins because the composed angle gradients exceed
the BF16 limits. In the split batch, the VTC initial-angle gradient
also exceeds the limit. See
[the long-sequence analysis](TRACKING.md#long-sequence-siso-gradients)
before interpreting the upstream gradient diagnostics.

The three Mamba2 model tests and the four optional SwiGLU branch
tests require an ABI-compatible `causal-conv1d`. The latter skip when
the extension is unavailable. See [the split convolution discrepancy](TRACKING.md#upstream-discrepancies)
for a way to run the same branch checks against the frozen caller.
On this PyTorch build we used the following commands in the isolated
test environment.

```sh
CUDA_HOME=/usr/local/cuda-12.9 MAX_JOBS=2 CAUSAL_CONV1D_FORCE_BUILD=TRUE \
  python -m pip install --no-build-isolation --no-deps causal-conv1d==1.7.0
(cd mamba-vtc && python -m pytest -q tests/test_determinism.py tests/ops/triton/test_vtc_split.py)
for arm in ref vtc; do
  (cd "mamba-$arm" && python -m pytest -q tests/test_generation.py)
done
```

### Optional MIMO caller checks

The TileLang MIMO operator consumes the Triton angle scan and both
segment-sum implementations. Its own forward and backward lie outside
the paired suite. With the same PyTorch and CUDA installation we used
the following packages for these additional tests. Use a separate
environment if TileLang is already installed. The two large smoke
cases require more shared memory per block than the RTX 5090 offers.
All four N16 backward comparisons use the original numerical checks.
The separate [public MIMO check](TRACKING.md#fp64-check-of-the-public-mimo-caller)
tests the full output and all 14 gradients against a CPU FP64 token
recurrence. It uses the rank-2 configuration from the module tests.
In our environment,
`apache-tvm-ffi==0.1.12` failed on import when registering
`ir.DictAttrs`. Version 0.1.7 loaded successfully.

```sh
python -m pip install tilelang==0.1.8 apache-tvm-ffi==0.1.7 \
  torch-c-dlpack-ext==0.1.5 cloudpickle==3.1.3 z3-solver==4.15.4.0
export TRITON_F32_DEFAULT=ieee NVIDIA_TF32_OVERRIDE=0 CUDA_HOME=/usr/local/cuda-12.9
for arm in ref vtc; do
  python benchmarks/mamba/mimo_composed.py "$arm"
  (cd "mamba-$arm" && python -m pytest -q --tb=short tests/modules/test_mamba3_varlen.py \
    tests/ops/tilelang/test_mamba3_mimo.py -k 'True or smoke')
  (cd "mamba-$arm" && python -m pytest -q --tb=short tests/ops/tilelang/test_mamba3_mimo.py \
    -k 'N16_P64_R4_C8_BB128 and (test_mamba_mimo_bwd_combined_relative or test_bwd_varlen_relative)')
  (cd "mamba-$arm" && python -m pytest -q --tb=short tests/ops/tilelang/test_mamba3_mimo.py \
    -k 'N16_P64_R4_C8_BB128 and bwd and prereduce')
done
```
