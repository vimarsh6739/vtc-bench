# Liger integration notes

The [first integration](https://github.com/vimarsh6739/Liger-Kernel/compare/b8acbbef029e0ee1de00a2b04c4c858d924387cf...e4f733e1895c0c721bc5c1dab5bde4d34a82ff0e)
contains 37 commits. Each covers one operator or kernel. The two kernels
in `LigerMHCCoeffsFunction` have separate commits, as do the ordinary
and packed SwiGLU operators. `liger-ref` stays at the LinkedIn revision.
The CUDA Triton paths in `liger-vtc` use `vtc.autodiff` with fast math.
The [second pass](https://github.com/vimarsh6739/Liger-Kernel/compare/e4f733e1895c0c721bc5c1dab5bde4d34a82ff0e...0baef53606831b8a71c4c819fa4b496c1c0b7b14)
adds the fused MLP and tunes the largest kernel time ratios. See
[the protocol and coverage list](README.md) and [results](performance.md).

## Translation choices

| Operators | What the generated kernel differentiates and what the caller does |
| --- | --- |
| Squared ReLU, GEGLU, SwiGLU | Differentiate the elementwise primal. Use native `tl.sigmoid` in SwiGLU. The compiler bounds the exponential for large negative gates. Match the gate rounding point on low-precision paths. |
| Dense and streaming softmax | Save logits. Express the largest probability as residual probability mass in the differentiated primal. This preserves its small gradient when a probability rounds to one. Use a static loop bound for wide rows. Both attention callers keep logits. |
| Sparsemax | Keep the sort in forward. Differentiate the affine projection onto the face selected by the positive support of the saved result. Ties at the threshold have a separate check. |
| LayerNorm, GroupNorm, RMSNorm, fused add, modulation and PolyNorm | Keep normalization statistics available to reverse mode through `saved_output_args` where applicable. Use native `tl.rsqrt`. Compute shared parameter gradients with FP32 accumulators and retain the configured rounding of the forward product. The residual output receives its own seed. |
| Dynamic Tanh and MoE | Supply raw tensors to Triton autotuning. The adapter wraps them in activities inside each trial and resets accumulators between candidates. Reverse expert GEMMs need smaller tiles than the forward search. The MoE VJPs use the chosen routes, post-activation and expert outputs. Input contributions from different tiles accumulate in FP32. |
| Fused MLP | Use Liger's host TMA descriptors and forward autotuner for the gate and up projections. Reverse builds descriptors from raw pointers on device and differentiates the same projection and SiLU expression. Keep the activated result for the PyTorch down projection. Drop the two preactivation buffers. TMA reductions accumulate in FP32, then cast back to the input dtype. |
| Embedding and rotary embeddings | Indices and angle tables are passive. Repeated IDs accumulate into a zeroed table. Differentiate rotary transforms with separate outputs. The rotated primal is unnecessary in the VJP. Pass the cotangents with `DuplicatedNoNeed.from_seed`, which preserves them across calls. |
| CE, KL, TVD, JSD, CE + TVD and their projected variants | For losses that emit a logits gradient in forward, use the row loss and its seed in one generated launch. Keep chunking, GEMMs and final scaling in the wrapper. Preserve the separate target and remaining mass in CE. Keep tied maxima differentiable in KL. Pass a passive view of the logits when the row shift cancels. |
| Vocabulary-parallel CE | Differentiate local row sums and target selection. The wrapper keeps all-reduces and seeds the local statistics using global normalizers. Save logits and per-row scalars instead of the FP32 matrix of exponentials. |
| GRPO and score centering | Mark the old policy and detached weighting terms passive. Token GRPO has one VJP. Sequence GRPO first reverses clipping, sequence reduction and KL, then reverses selected log probabilities. The timed case uses token sampling. Score centering keeps policy weights detached while differentiating selected log probabilities. |
| Attention and mHC | Differentiate the two local attention products and softmax, or the two causal masks and normalization around PyTorch convolution. Attention residuals can reuse saved weights and inverse RMS. Separate mHC projection and Sinkhorn VJPs avoid saving an iteration history. Pre- and post-mixing each have one VJP. |

The comparison covers derivatives of individual Triton programs. Host
reductions, distributed collectives and surrounding PyTorch operations
remain the caller's responsibility. This is relevant to the kernel versus
step comparison, especially for projected losses and parameter reductions.

## What the integration exposed

[Standalone probes](probes.py) separate VTC limitations from library
behavior. Run each in a fresh process. They have no Liger dependency.
A failing probe exits nonzero so a future compiler fix is visible.

```sh
python benchmarks/liger/probes.py guarded_load
python benchmarks/liger/probes.py masked_load
```

The probes use fast math on an NVIDIA RTX 5090 with Triton
`3.9.0+git5155a9a3` and PyTorch `2.12.0a0+git0d62256`. The first pass
used VTC `0.1.0.dev32` with Enzyme AD `0.0.10+vtc.0ad2f3d54.716ea82b7`.
VTC `0.1.0.dev33` uses `0.0.10+vtc.fae117104.716ea82b7`. Gradient errors
below are maximum absolute differences from PyTorch FP64.

| Probe | First observation | Result with dev33 |
| --- | --- | --- |
| `descriptor`, `device_descriptor` | Reverse classifies an active host descriptor as a scalar. | The host form still fails. Device descriptors pass with zero gradient error on a 16 × 16 square. |
| `device_rsqrt`, `native_rsqrt` | The CUDA `__nv_rsqrtf` call had no reverse rule. | Both pass. The CUDA call has error `3.08e-6` and `tl.rsqrt` has error `1.18e-6` or less. |
| `sigmoid`, `stable` | At 33 of 256 inputs the derivative of `x * tl.sigmoid(x)` was nonfinite. A bounded exponential fixed it. | Both the native and bounded versions now have finite derivatives with error below `1e-7`. |
| `dynamic`, `bounded`, `conditional` | A runtime trip count prevents a constant bound on temporary storage. A constant loop inside a data-dependent branch yields an unsupported tape value. | Both limitations remain. The unconditional constant loop passes with error below `5e-8`. Specialize known trip counts and move loops outside branches when valid. |
| `guarded_load`, `masked_load` | An immutable read inside a conditional in a loop still gets saved for reverse. | The guarded read uses 1,024 bytes of global scratch per program. Moving the read to loop scope with the same predicate as a mask uses zero. Both have zero gradient error. |

This last pattern matters for projected KL. The compensation branch
needed two tiles per iteration, one BF16 and one FP32. Saving 8,192
elements of each type per row used 24 MiB across 512 rows. Masking the
loads dropped compiler scratch from 49,184 to 32 bytes per row. A
compiler that can replay immutable loads under the same branch guard
could handle this automatically.

The MLP now works through the `device_descriptor` path. A rank-two
`TensorDescriptor` argument from the host expands into the descriptor,
two sizes and two strides. The VTC binder expects one activity for each
Triton argument, so active host descriptors still need a calling
convention for the extra metadata. Building the descriptors inside
the primal leaves the launch ABI as ordinary pointers.

Two compiler changes help with those device descriptors. Reverse reloads
eligible immutable input tiles without saving them per loop iteration.
It can also omit writes to a dead output if all views of its base are
write-only. For a single assignment it can read the original seed directly.
The repeated-store test still requires a private copy so the second
assignment consumes the seed only once. On the isolated BF16 MLP
projection, omitting the output reduced the incremental PyTorch peak from
4.75 to 4.25 MiB. All three gradient errors were below 0.18% relative L2.

The same seed API applies to rotary embeddings. If the compiler proves
the primal argument unused, its address can overlap the seed. VTC still
copies when a live argument overlaps or the derivative modifies the seed.
In the RoPE trial with separate outputs, borrowing Q and K saves two
copies totaling 20 MiB. The peak fell from 80 to 60 MiB, the same
peak as the initial translation.

### Possible API work

The following recurring patterns still need caller code.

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

Both implementations passed all **37 cases in each of three runs**.
Each run checks 127 tensors per implementation against CPU FP64. This
gives 762 comparisons before extra boundary checks and the second
backward with zero cotangents. The table gives the largest relative L2
error observed for any individual output or gradient in each run.

| Run | Liger | VTC | Largest VTC error |
| --- | ---: | ---: | --- |
| Representative BF16 | 0.00906 | 0.00452 | Attention residual weight gradient |
| Small FP16 | 0.00248 | 0.000637 | Projected KL weight gradient |
| Small FP32 | 5.42e-6 | 1.37e-6 | Projected KL weight gradient |

The FP32 run uses the [compact MLP option](README.md#run-from-the-repository-root)
on both sides. The BF16 and FP16 runs use the native MLP candidates.
The initial 36-function integration checked 122 tensors per side in
each run. Adding the MLP contributed one output and four gradients.

All reported ratios require both arms to pass. Selected additional
checks on this host included the following.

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
* The dev33 wheels also passed FP32 and BF16 gradient checks on
  100,003-column softmax and on sequence GRPO with an explicit old
  policy, an implicit old policy and a bias-corrected KL term. Sequence
  GRPO has two VJPs and stays outside the token-level timing comparison.
* The fused MLP passed 59 upstream tests and one added FP64 check for
  projection gradients. The misaligned TMA shape is an expected failure.
  Before FP32 accumulation, BF16 gate gradients failed two Llama checks.
  The upstream thresholds are unchanged.
* The tuned versions passed 34 mHC tests, 96 projected KL tests,
  107 JSD tests, 81 projected JSD tests, 28 CE + TVD tests, 322 CE
  tests and 291 projected CE and backend tests. The normalization
  suites passed 60 LayerNorm, 133 RMSNorm and 242 modulated RMSNorm
  cases. Eight RMSNorm cases were expected failures.
* One early Dynamic Tanh run disagreed with PyTorch on a 1 × 1 × 1,023
  input. All six VJP configurations matched the FP64 input gradient
  within `6.2e-8` absolute error. A separate stream-order test reproduced
  a race between a queued read and the graph timer's first buffer reset.
  Synchronizing the caller stream before timing a candidate fixed that
  race. All 27 Dynamic Tanh tests then passed.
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
