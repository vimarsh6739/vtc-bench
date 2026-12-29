# Liger integration notes

The [first integration](https://github.com/vimarsh6739/Liger-Kernel/compare/b8acbbef029e0ee1de00a2b04c4c858d924387cf...e4f733e1895c0c721bc5c1dab5bde4d34a82ff0e)
contains 37 commits. Each covers one operator or kernel. The two kernels
in `LigerMHCCoeffsFunction` have separate commits, as do the ordinary
and packed SwiGLU operators. `liger-ref` stays at the LinkedIn revision.
The CUDA Triton paths in `liger-vtc` use `vtc.autodiff` with fast math.
See [the protocol and coverage list](README.md).

## Translation choices

| Operators | What the generated kernel differentiates and what the caller does |
| --- | --- |
| Squared ReLU, GEGLU, SwiGLU | Differentiate the elementwise primal. Bound the exponential in SiLU so large negative gates have finite derivatives. Match the gate rounding point on low-precision paths. |
| Dense and streaming softmax | Save logits. Express the largest probability as residual probability mass in the differentiated primal. This preserves its small gradient when a probability rounds to one. Use a static loop bound for wide rows. Both attention callers keep logits. |
| Sparsemax | Keep the sort in forward. Differentiate the affine projection onto the face selected by the positive support of the saved result. Ties at the threshold have a separate check. |
| LayerNorm, GroupNorm, RMSNorm, fused add, modulation and PolyNorm | Keep normalization statistics available to reverse mode through `saved_output_args` where applicable. Use native `tl.rsqrt`. Compute shared parameter gradients with FP32 accumulators and retain the configured rounding of the forward product. The residual output receives its own seed. |
| Dynamic Tanh and MoE | Supply raw tensors to Triton autotuning. The adapter wraps them in activities inside each trial and resets accumulators between candidates. Reverse expert GEMMs need smaller tiles than the forward search. The MoE VJPs use the chosen routes, post-activation and expert outputs. Input contributions from different tiles accumulate in FP32. |
| Embedding and rotary embeddings | Indices and angle tables are passive. Repeated IDs accumulate into a zeroed table. Linear in-place rotary transforms use private seed buffers. Strided RoPE differentiates the out-of-place transform. |
| CE, KL, TVD, JSD, CE + TVD and their projected variants | For losses that emit a logits gradient in forward, use the row loss and its seed in one generated launch. Keep chunking, GEMMs and final scaling in the wrapper. Preserve the separate target and remaining mass in CE. Keep tied maxima differentiable in KL. Pass a passive view of the logits when the row shift cancels. |
| Vocabulary-parallel CE | Differentiate local row sums and target selection. The wrapper keeps all-reduces and seeds the local statistics using global normalizers. Save logits and per-row scalars instead of the FP32 matrix of exponentials. |
| GRPO and score centering | Mark the old policy and detached weighting terms passive. Token GRPO has one VJP. Sequence GRPO first reverses clipping, sequence reduction and KL, then reverses selected log probabilities. The timed case uses token sampling. Score centering keeps policy weights detached while differentiating selected log probabilities. |
| Attention and mHC | Differentiate the two local attention products and softmax, or the two causal masks and normalization around PyTorch convolution. Attention residuals can reuse saved weights and inverse RMS. Separate mHC projection and Sinkhorn VJPs avoid saving an iteration history. Pre- and post-mixing each have one VJP. |

The comparison covers derivatives of individual Triton programs. Host
reductions, distributed collectives and surrounding PyTorch operations
remain the caller's responsibility. This is relevant to the kernel versus
step comparison, especially for projected losses and parameter reductions.

## Where VTC could help

[Standalone probes](probes.py) separate VTC limitations from library
behavior. Run each in a fresh process. They have no Liger dependency.
A failing probe exits nonzero so a future compiler fix is visible.

```sh
python benchmarks/liger/probes.py native_rsqrt
python benchmarks/liger/probes.py device_rsqrt
```

Baseline on NVIDIA RTX 5090, VTC `0.1.0.dev32`, Enzyme AD
`0.0.10+vtc.0ad2f3d54.716ea82b7`, Triton `3.9.0+git5155a9a3` and
PyTorch `2.12.0a0+git0d62256`.

| Probe | Observation | Implication |
| --- | --- | --- |
| `descriptor` | The reverse binder classifies the active Triton host tensor descriptor as a scalar. | This blocks the original fused MLP. Descriptor binding would be the first step. The probe cannot establish whether downstream lowering supports its loads and stores. |
| `device_rsqrt`, `native_rsqrt` | The CUDA `__nv_rsqrtf` call has no reverse rule. Native `tl.rsqrt` passes with maximum absolute gradient error `1.18e-6` or less. | Canonicalizing the library call or adding a rule would avoid rewriting the normalization source. |
| `sigmoid`, `stable` | At 33 of 256 inputs the derivative of `x * tl.sigmoid(x)` was nonfinite. Bounding the exponential removed all nonfinite values and reduced the maximum gradient error below `1.1e-7`. | A stable derivative of the original idiom would help gates. |
| `dynamic`, `bounded`, `conditional` | A runtime trip count cannot prove a bound for temporary storage. The constant loop passes. The same constant loop under a data-dependent branch hits an unsupported `scf.yield` of the tape. | Specialize known trip counts or hoist loops where valid. General support requires compiler work. |

The following are recurring caller patterns. They suggest possible API
work and have no new VTC options in this integration.

* **Partial detachment.** One logits pointer can be active for the loss
  and passive for the cancelling maximum or importance weights. A
  value-level stop-gradient operation would avoid passing a second
  alias and in some cases repeating the computation. Marking the entire
  argument constant would drop a real gradient.
* **Accumulator precision.** The generated shadow shares the primal
  pointer type. Several reductions therefore pass an FP32 copy of a
  low-precision input and cast back inside the kernel. Wider internal
  accumulation could reduce conversions and temporary memory.
* **Reverse autotuning.** DyT and MoE both unpack activities to let
  Triton reset fresh accumulation buffers between trials. A shared
  adapter could handle resets and independent forward and reverse tiles.

## Correctness evidence

In the initial integration each arm passed 122 tensor checks over the
36 representative BF16 cases and 122 per arm for each small FP16 and
FP32 run. These counts omit extra boundary checks and zero cotangents.
All reported ratios require both arms to pass. Selected additional checks
on this host included the following.

* All 79 local and 16 two-rank vocabulary-parallel CE tests passed.
  The 32 tests requiring four or eight GPUs were skipped. Two score
  centering distributed tests passed. Nine higher-rank DTensor cases
  were marked expected failures for insufficient devices.
* All 19 MoE cases and four Mixtral cases passed. The representative
  MoE pair passed with the default autotuners and with the one-candidate
  smoke setting. The original BF16 Mixtral failure affected 76 of
  131,072 input-gradient elements. FP32 accumulation fixed it without a
  tolerance change.
* The 156 softmax and attention tests, 24 additional backend softmax
  tests and 24 selected `torch.compile` tests passed. The GRPO and
  selective log-softmax suite passed 193 cases and skipped 17 unsupported
  combinations. All 76 Qwen2-VL cases ran with Transformers 5.0.0.
* These are targeted operator tests. The 32 GiB host excludes tests
  requiring 36 GiB. Optional CuTe DSL and cuTile paths were unavailable.
  The upstream embedding suite skips 11 experimental cases. The fork
  adds a repeated-ID regression. Model convergence and non-CUDA
  backends are outside this comparison.

Some fork tests also changed. Direct kernel tests now call the corresponding
VTC launcher, and KL includes tied maxima. The BF16 GEGLU MLP case uses
Liger's FP32 distance comparison and has a separate FP64 check for the
gate gradients at rounding boundaries. The tiled SwiGLU test checks each
schedule's gradients independently against FP64. Its forward check is
unchanged. The reference submodule and its tests are unmodified.
