# VTC benchmarks

## Compiler and regression checks

Keep these results separate from performance comparisons.

* [DFlash window](dflash_window_vjp/) compiles the upstream kernel and reproduces a reverse tape failure. Exit 2 identifies a known tape diagnostic. The staged compiler cannot prove a bound for the window loop.
* [AdamW LLVM probe](adamw/llvm-ad/probe.py) isolates an LLVM Enzyme failure on inline PTX loads. It uses LLVM `opt` and its plugin for this comparison only. The [Triton benchmark](adamw/) measures JVPs and VJPs at TTIR.
* [Published TTIR replay](ttir_study/replay_prior.py) checks two backward implementations against FP64. Its LayerNorm case exposes an input-gradient error in the published backward.
* [HDRNet’s original CUDA operator](hdrnet/cuda/) with `--as-published` reproduces a guide-gradient discrepancy at depth-bin boundaries. The default extraction corrects that convention.
* [SwiGLU’s sigmoid tail](liger_swiglu/checks.py) and the [released iMeanFlow rotation](meanflow_rope/model.py) are numerical diagnostics within larger performance studies. Inspect the tail CSV and the released model’s tangent error separately.

[SAXPY](saxpy/) and [two-key draft attention](dflash_replay/) are small correctness examples. [Attention](attention/) and [EAGLE-3](eagle3/) deliberately vary loop scheduling around AD. Use the rolled schedules to exercise tape lowering.

## Artifact evaluation

Start in `benchmarks/` after [setting up VTC](../README.md#artifact-evaluation). Kernel measurements use `vtc.fwddiff` and `vtc.autodiff`. Functional PyTorch launchers bind derivative kernels with `vtc.torch.autograd`. Studies of saved values, seed ownership and buffer donation retain their own memory contracts. The [TTIR helper](ttir_passes.py) runs custom MLIR pipelines through the installed Enzyme-JAX FFI.

```sh
run=$(mktemp -d)
git rev-parse HEAD > "$run/benchmark-revision.txt"
python -m pip freeze > "$run/packages.txt"
python - <<'PYTHON' > "$run/compiler-hashes.txt"
import hashlib
import vtc._autodiff
import vtc.torch
from enzyme_ad.jax import enzyme_call

for module in (vtc._autodiff, vtc.torch, enzyme_call):
    with open(module.__file__, "rb") as source:
        print(module.__name__, hashlib.file_digest(source, "sha256").hexdigest())
PYTHON
python -m torch.utils.collect_env > "$run/environment.txt"
python saxpy/saxpy.py > "$run/saxpy.ttir" &&
  python saxpy/saxpy.py --steps 3 > "$run/saxpy-time.ttir" &&
  echo "Both gradient checks passed. Outputs in $run"
```

Both [SAXPY runs](saxpy/) check the primal, the gradient with respect to `y`, and consumption of the output seed. The expected gradient is the seed for straight SAXPY and 15 times the seed after three loop iterations. These checks need no dataset or checkpoint.

For a standard AD evaluation, run [GradBench LogSumExp](gradbench_lse/). Its validator checks the primal and gradient against C++ over ten sizes and saves a JSON-lines transcript. For a full model, run the [RoPE-ViT training step](mixed_rope/) and compare the logits and all 176 parameter gradients on the released checkpoint. Keep the transcript or model CSVs alongside the revision and environment for each evaluation.

## Ablations

Each row identifies the comparison that answers one question. Use the same inputs, seeds and hardware for both sides. Record compilation failures separately from timings.

| Question | Comparison | What to measure |
| --- | --- | --- |
| Does optimizing TTIR before AD help? | Compare `post` and `both` for [AdamW](#comparing-pass-placement) and the [recurrent projection](ttir_study/placement.py). | Derivative latency and emitted TTIR |
| Can loop scheduling avoid a reverse tape? | Vary unrolling before and after AD in [attention](attention/) and [EAGLE-3](eagle3/). Keep the rolled loop as the control. | Compilation and gradient accuracy for both workloads, plus attention latency |
| What does detaching the softmax shift change? | Compare `ad_licm` and `ad_detached` at the same key count and warp count in [batched DFlash](dflash_vjp/). | Query VJP error and latency |
| Does centering the seed reduce cancellation? | Compare `tensor-control`, `tensor-centered` and `tensor-pivot` in the [softmax study](ttir_study/). | FP64 error across seed regimes and held-out latency |
| Should the JVP use the primal tile? | Time the same [Gated DeltaNet JVP](gated_delta_schedule/) with the tiles selected for the primal and JVP. | Paired latency on a held-out seed |
| What changes when PyTorch requests the tangent separately? | Compare the fused `generated` JVP and the separate `vtc_torch` launches for [iMeanFlow](meanflow_rope/) at identical launch settings. | Operator latency and eager model time |
| Which gradient buffers need initialization or copies? | Compare the [SwiGLU](liger_swiglu/) writeback stages and the [GroupNorm](groupnorm/) pointer and tile-value VJPs. | [SwiGLU backward kernel latency](liger_swiglu/kernel_only.py), forward and backward latency, seed ownership and SwiGLU peak memory |
| How does VTC compare with upstream FLA? | Run [FLA normalization](fla_norm/) with `--scope full` and `--scope backward`. | Q/K kernel latency and gradient error |
| Which saved-state simplifications help? | Compare `paired-ad`, `paired-ad-finite` and `paired-ad-fold` in [FLA normalization](fla_norm/). | Q/K latency and gradient error |
| How much does restricting activity save? | Compare `generated` and `full_projected` in [AdamW](adamw/) mode `vjp_g`, or `stock` and `stock-frozen` for the [Qwen gate](qwen_frozen_gate/). | Operator latency and active input gradients |

### Comparing pass placement

Run an existing benchmark once per placement from `benchmarks/`. This example compares AdamW's forward and reverse derivatives on the same inputs.

```sh
run=$(mktemp -d)
for placement in none pre post both; do
  python run_placement.py "$placement" adamw/bench_adamw.py \
    --modes jvp vjp --csv "$run/adamw-$placement.csv"
done
```

Compare `post` with `both` to measure the effect of VTC's extra native Triton passes before AD.
All four placements retain Triton's ordinary compiler passes. VTC's default
Enzyme-JAX pipeline runs `enzyme-triton-opt` before and after AD in every
placement. An explicit `pass_pipeline` controls its own Enzyme-JAX passes.
The [shared helper](test_utils.py) applies the selected placement to public VTC calls in the benchmark process. Workloads calling the Enzyme-JAX FFI directly supply their own pipeline.

## Workloads

Each folder lists its inputs, run commands, upstream revision and any additional compiler passes it uses.

| Workload | What to run |
| --- | --- |
| Liger Kernel | [Paired reverse-mode operators](liger/) with independent FP64 checks and separate kernel and GPU step timings |
| Single-kernel JVPs | [Paired upstream and VTC kernels](jvp/) from Qwen influence scoring, MirrorOPD, DrainSinkhorn, latent bounded interfaces, rCM and Luma TVM |
| Mamba | [Twelve training kernels](mamba/) with FP64 forward and reverse checks for [SSD, normalization, SwiGLU and Mamba-3](mamba/TRACKING.md) |
| NeMo Speech | [Ten training kernels](nemo/), including RNN-T, CTC, convolution and packed attention, with [independent FP64 checks](nemo/TRACKING.md) |
| Language models | [Qwen3.5 next-token JVP](qwen_gdn_sensitivity/) and [LoRA training with a frozen gate scale](qwen_frozen_gate/). The gate VJP passes, but the whole optimizer update exceeds the benchmark’s error threshold. |
| Vision and audio | [RoPE-ViT training step](mixed_rope/), [iMeanFlow velocity JVP](meanflow_rope/), [HDRNet low-light training](hdrnet/training/) and [Whisper word alignment](whisper_alignment/) |
| Inverse problems and optimization | [M87 closure-phase fit](m87/), [two-depth hologram](hologram/), [MovieLens factorization](movielens/) and [AdamW validation hypergradient](adamw/) |
| Attention | [PyTorch FlexAttention JVP](flex_attention_jvp/), [Triton tutorial Q/K/V backward](attention/) and [EAGLE-3 split-merge backward](eagle3/) |
| Speculative decode controls | [Two-key teaching example](dflash_replay/), [batched query VJP](dflash_vjp/) and [actual DFlash window kernel](dflash_window_vjp/). The window kernel compiles forward. Its reverse needs a provable tape bound. |
| Recurrent layers and normalization | [FLA Gated DeltaNet JVP](gated_delta_jvp/), [tile selection](gated_delta_schedule/), [FLA Q/K normalization](fla_norm/), [Liger SwiGLU](liger_swiglu/) and [Liger GroupNorm](groupnorm/) |
| AD comparisons | [GradBench LogSumExp](gradbench_lse/), [softmax scheduling and numerical error](ttir_study/) and [source size versus runtime](code_comparison/) |

Generate measurements locally and pass those files to the plotting scripts. The [FiveK input manifest](hdrnet/training/fivek/sources.csv) lists dataset splits and file checksums.

## Interpreting validation

* Inspect [Qwen’s frozen-gate](qwen_frozen_gate/) `run.json` for `quality_failures` before comparing whole-step timings. The operator check and the adapter-update check measure different quantities.
* The [HDRNet LoL](hdrnet/training/) epoch passed at batch sizes 4 and 8. At batch size 1, repeated runs of the same implementation can exceed the epoch tolerances.
* The [FlexAttention tile sweep](flex_attention_jvp/tune.py) records hardware limits separately. On RTX 5090 the 64 × 128 JVP requests 131,072 bytes of shared memory with 101,376 available. The other ten tiles passed.

## Reverse-mode tape requirements

VTC lowers bounded tapes to per-program scratch after the second `enzyme-triton-opt` pass. The explicit Transform schedules in [attention](attention/) and [EAGLE-3](eagle3/) keep both optimizer passes and insert their schedule immediately before the selected pass.

The following checks used VTC `0.1.0.dev1` with the staged wheel.

* On RTX 5090, rolled streaming attention passed the FP64 reference checks at 32, 33 and 128 keys for causal attention and 128 keys for dense attention. Dense `tutorial-static` also passed at 128 keys. The EAGLE-3 split merge passed with the loop rolled and with unrolling after AD.
* Of 30 archived reverse programs, 23 compiled to SM120 cubins after lowering 177 tape allocations. Two of those FlexAttention specializations requested more shared memory than the GPU provides. Compilation alone does not establish launchability or gradient accuracy.
* The DFlash window VJP lacks a provable constant bound. Four tutorial attention and two grouped EAGLE-3 first-stage probes exceed the signed 32-bit scratch offset range with the inferred bounds.

### Historical results before tape lowering

Checked on RTX 5090 with [VTC a15ff5e](https://github.com/EnzymeAD/vtc/commit/a15ff5ecc981c7ac3033e11e97ca31e8d4ade645), Triton 3.9.0 and the Triton-enabled `enzyme_ad` 0.0.10 wheel. Each blocked case below produced `memref.alloc` in the differentiated MLIR and failed when Triton parsed that operation. Each count is the number of allocation operations in one specialization.

| Existing VJP | Where a tape is needed | Passing controls |
| --- | --- | --- |
| [DFlash window](dflash_window_vjp/) | The upstream sliding-window query VJP emits 7 allocations. | The forward compiles. The separate [batched scalar VJP](dflash_vjp/) runs. |
| [Tutorial attention](attention/) | At 128 tokens, `tutorial` and `tutorial-static` emit 14 allocations for causal attention and 7 for dense attention. Causal `tutorial-pre-ad` emits 56. | Causal `tutorial-query-blocks` passes at 64 and 128 tokens. Dense `tutorial-pre-ad` passes at 128. |
| [Streaming attention](attention/) | `stream-rolled` and `stream-post-ad` emit 6 allocations with multiple key tiles. The rolled case passes at 32 keys and fails at 33. | `tile`, `stream-unrolled` and `stream-pre-ad` pass. |
| [EAGLE-3](eagle3/) | The split merge emits 5 allocations with `--unroll none` or `--unroll after`. | The default `--unroll before` passes all three split configurations. |

The following results come from **additional reverse compilations** of kernels normally measured in forward mode. The corresponding JVPs or forward checks pass.

| Kernel | Reverse probe |
| --- | --- |
| [Gated DeltaNet](gated_delta_jvp/), [tile sweep](gated_delta_schedule/) and [Qwen sensitivity](qwen_gdn_sensitivity/) | The shared recurrence emits 12 allocations with all five inputs active at 5, 16, 64, 256 and 2,048 tokens. This also holds for the tuned 2,048-token tile. A single step compiles. |
| [FlexAttention](flex_attention_jvp/) | Both WAN cross-attention shapes, dense self-attention, and TritonBench value-only, no-op and relative-bias kernels emit 3–8 allocations. The softcap VJP stops earlier at a missing adjoint for `__nv_tanhf`. |
| [EAGLE-3 grouped decode](eagle3/) | Stage 1 with Q/K/V active emits 7 allocations at prefix lengths 127 and 511. The regular decode check differentiates stage 2. |

The [iMeanFlow](meanflow_rope/) activation VJP completed and matched FP64 at batch sizes 1, 8 and 32. For a new specialization, run `vtc.autodiff(kernel, keep_temps=True).warmup(..., grid=...)` in a fresh Triton cache and inspect `triton-enzyme-out-*.mlir` alongside the compiler diagnostic.
