# Liger Kernel reverse mode

The [frozen source](https://github.com/linkedin/Liger-Kernel/tree/b8acbbef029e0ee1de00a2b04c4c858d924387cf/src/liger_kernel/ops)
and the [VTC fork](https://github.com/vimarsh6739/Liger-Kernel/tree/vtc/src/liger_kernel/ops)
expose the same training functions. The submodule pins in this repository
select the exact revisions. The runner calls the public autograd functions
with synthetic data, checks the generated launches and evaluates results
against PyTorch in CPU FP64.

## Run from the repository root

Use the [VTC environment](../../README.md#artifact-evaluation) with CUDA
PyTorch and Triton. Each worker imports its own checkout directly. Neither
a model checkpoint nor a separate Liger installation is needed.

```sh
git submodule update --init -- liger-ref liger-vtc
python run-benchmark.py liger --coverage
python run-benchmark.py liger --list
python -m unittest discover -s benchmarks/liger
python run-benchmark.py liger --op softmax --check-only
python run-benchmark.py liger --op softmax
```

The RTX 5090 host used `TRITON_PTXAS_PATH=/usr/local/cuda-12.9/bin/ptxas`.
Choose one visible GPU for a comparison. The default is one BF16 squared
ReLU case. Repeat `--op` for a subset. `--small` exercises short rows and
masked tails. `--dtype` accepts `bf16`, `fp16` and `fp32`.

```sh
python run-benchmark.py liger --full --check-only --report results/liger-checks.json
python run-benchmark.py liger --full --small --dtype fp16 --check-only
python run-benchmark.py liger --full --small --dtype fp32 --check-only --compact-mlp
python run-benchmark.py liger --single-kernel --report results/liger-kernels.json
python run-benchmark.py liger --op mhc_coeffs --op fused_moe
```

For FP32 correctness the runner defaults to IEEE dot products. On the
RTX 5090 the native MLP training candidates exceeded the 99 KiB shared
memory limit in both checkouts. `--compact-mlp` offers a smaller
32 × 32 × 32 tile with one stage and four or eight warps in both workers.
It preserves the descriptor hooks and scopes the tuner changes to the MLP
call. The report records the override. It is restricted to FP32 checks.
All timings use the native launchers.

To run the smoke suite with Liger's one-candidate MoE setting, set
`LIGER_FUSED_MOE_AUTOTUNE=0` before invoking Python. Both workers inherit
it. Leave it unset for the usual autotuned runs. The runner lets native
tuners select their own configurations and records the observed launches.

## Coverage

[The registry](cases.py) assigns every public `*Function` exported from
`liger_kernel.ops` at the reference pin. `--coverage` checks the inventory
by parsing the frozen file and fails on omissions or duplicate assignments.
There are **37 paired functions out of 40**. Each row below represents one
or more autograd calls, with one primary configuration per function. The
coverage count refers to public functions, not every flag or model.

| Family | Cases | Representative inputs |
| --- | --- | --- |
| Activations | `relu_squared`, `geglu`, `swiglu`, `swiglu_packed`, `dyt` | 2,048 × 4,096, separate or packed gates |
| Normalization | `softmax`, `sparsemax`, `layer_norm`, `rms_norm`, `poly_norm`, `fused_add_rms_norm`, `modulated_rms_norm`, `group_norm` | 2,048 rows of width 4,096. GroupNorm uses 32 × 128 × 2,048 with 32 groups |
| Embedding | `embedding` | 4,096 indices into 8,192 × 1,024 weights with repeats and untouched rows |
| Rotary | `rope`, `rope_strided`, `llama4_rope`, `qwen2vl_mrope` | Batch 2, 2,048 tokens, 16 Q and 4 K heads of width 128 |
| Distribution losses | `kl_div`, `tvd`, `jsd`, `fused_ce_tvd` | 512 × 16,384, with ties or ignored labels where applicable |
| Cross entropy | `cross_entropy`, `vocab_parallel_cross_entropy` | 512 × 32,000, TP = 1 for timing |
| Projected losses | `fused_linear_cross_entropy`, `fused_linear_kl_div`, `fused_linear_jsd`, `fused_linear_score_centering` | 512 tokens and one logits chunk, with vocabulary sizes 2,048, 8,192, 2,048 and 4,096 |
| Policy | `grpo` | 4 × 128 tokens, vocabulary 16,384, token-level sampling |
| Residual mixing | `attn_res`, `mhc_pre`, `mhc_post_res` | Four streams, 1,024 tokens, width 2,048 |
| MLP | `mlp` | Batch 2, sequence length 256, input width 256 and hidden width 512. Requires CUDA TMA (Hopper or later). |
| Composites | `mhc_coeffs`, `neighborhood_attention`, `multi_token_attention`, `fused_moe` | Four-stream mixing with eight Sinkhorn iterations, two attention problems of length 256, or 512 tokens sent to two of eight experts |

The five composites, including MLP, get full GPU step measurements only.
The MLP has one generated projection VJP and two handwritten Triton
backward kernels. Each of the other composites has multiple VJPs.
The three exclusions are `LigerTiledMLPFunction` (checkpointing an
arbitrary PyTorch module) and the two scaled linear
cross-entropy functions (CuTe DSL, cuTile or PyTorch paths).
[Integration notes](integration.md) cover saved state, caller changes,
test coverage and standalone VTC limitations. See [performance](performance.md)
for the paired measurements and remaining gaps.

## What a ratio means

The ranking is **VTC kernel time divided by handwritten Liger kernel
time**. A ratio above one is slower. `--single-kernel` selects the 32
functions with one comparable Triton launch in the differentiated phase.

* For ordinary backward calls the kernel column measures the VJP. The
  four reference RoPE operators reuse their launch name in both phases.
  The runner identifies the backward occurrence by stream order.
* Cross entropy, JSD and several fused losses compute gradients during
  forward. Their target is the joint value-and-gradient launch. The
  `phase` field in the report identifies this boundary for each case.
* `gpu_step` sums CUDA activity for a forward and backward, including
  gradient zeroing, casts, copies, reductions, GEMMs and other device work.
  It omits CPU gaps. For example, it includes the cost of preparing the
  sequence gradients outside the vocabulary-parallel CE kernel.
  A fast target kernel can have a slow training step.

The two checkouts run sequentially in separate, persistent spawn workers.
The runner warms compilation and tuning first. It records native code,
launch parameters, peak incremental tensor allocation and CUDA activity.
Calls that read device scalars run eagerly on both sides. Other calls
replay the complete step in a CUDA graph. Each repetition restores all
inputs and incoming cotangents with a separate graph outside the timed
interval, including buffers overwritten in place. A profiler start marker
and checks of the entire event sequence guard against partial traces.
Each reported time is the median of three batches. Each batch takes the
median of the middle 17 of 59 warmed replays.

Per-function JSON files under `results/liger/` keep measurements for
distinct inputs, GPU UUIDs, software versions, modes, event sequences,
launch metadata and binaries. When `llvm-readobj` is available the runner
fingerprints CUBIN native text, otherwise the whole binary. A matching
signature reuses timings and retains the measurement date. Both sides
still run correctness checks. `--retime` refreshes the matching entries.
Use a separate `--output-dir` for a different load or clock regime.
`--report` writes the selected results and any errors to one JSON file.
`--check-only` skips profiling and the timing cache.

## Correctness

Each worker checks every selected output and every active gradient against
an independent FP64 computation with the same quantized inputs and seeded
cotangents. A second backward with zero cotangents checks for stale
accumulators. Timed calls also repeat the FP64 check after replay. The
reference and VTC checks are independent. A reference failure does not
suppress a VTC check or produce a speedup. Input and cotangent hashes,
shapes, output types, device and software settings must match.

| Requested precision | Maximum relative L2 | Maximum relative Linf |
| --- | ---: | ---: |
| FP32 | 0.00001 | 0.00003 |
| FP16 | 0.003 | 0.008 |
| BF16 | 0.015 | 0.04 |

Both limits apply to each tensor using its FP64 norm with a `1e-30`
floor. A nonfinite error fails. By default the runner disables cuBLAS
TF32 and requests IEEE Triton dots for FP32. It records any explicit
environment overrides. VTC uses `fast_math=True` in all differentiations.

Sparsemax has multiple valid limiting derivatives at a support change.
The generator detects exact threshold ties in FP64 before calling either
implementation, draws replacements for the timed rows and checks every
removed row plus two fixed examples separately. At an exact tie only, the
rounded output selects the adjacent face. The oracle then computes the
projector on that face without inspecting the candidate gradient.
