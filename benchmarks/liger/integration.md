# Liger integration notes

The [first integration](https://github.com/vimarsh6739/Liger-Kernel/compare/b8acbbef029e0ee1de00a2b04c4c858d924387cf...e4f733e1895c0c721bc5c1dab5bde4d34a82ff0e)
contains 37 commits. Each covers one operator or kernel. The two kernels
in `LigerMHCCoeffsFunction` have separate commits, as do the ordinary
and packed SwiGLU operators. `liger-ref` stays at the LinkedIn revision.
The CUDA Triton paths in `liger-vtc` use `vtc.autodiff` with fast math.
The [second pass](https://github.com/vimarsh6739/Liger-Kernel/compare/e4f733e1895c0c721bc5c1dab5bde4d34a82ff0e...0baef53606831b8a71c4c819fa4b496c1c0b7b14)
adds the fused MLP and tunes the largest kernel time ratios. The
[dev34 changes](https://github.com/vimarsh6739/Liger-Kernel/compare/0baef53606831b8a71c4c819fa4b496c1c0b7b14...2b457b98761fae091895936e718de4e75431fa62)
apply the new VTC interfaces to the remaining high ratios. See
[the protocol and coverage list](README.md) and [results](performance.md).

## Translation choices

| Operators | What the generated kernel differentiates and what the caller does |
| --- | --- |
| Squared ReLU, GEGLU, SwiGLU | Differentiate the elementwise primal. Use native `tl.sigmoid` in SwiGLU. The compiler bounds the exponential for large negative gates. Match the gate rounding point on low-precision paths. |
| Dense and streaming softmax | Save logits. Express the largest probability as residual probability mass in the differentiated primal. This preserves its small gradient when a probability rounds to one. Use a static loop bound for wide rows. Both attention callers keep logits. |
| Sparsemax | Keep the sort in forward. Differentiate the affine projection onto the face selected by the positive support of the saved result. Ties at the threshold have a separate check. |
| LayerNorm, GroupNorm, RMSNorm, fused add, modulation and PolyNorm | Reuse forward statistics with `saved_output_args` for output buffers and `saved_value` for loop intermediates. Use native `tl.rsqrt`. Compute shared parameter gradients with FP32 accumulators and retain the configured rounding of the forward product. The residual output receives its own seed. |
| Dynamic Tanh and MoE | Pass the Triton tuner directly to VTC. It tunes the derivative independently and preserves seeds and nonzero gradients across trials. Reverse expert GEMMs need smaller tiles than the forward search. The MoE VJPs use the chosen routes, post-activation and expert outputs. Input contributions from different tiles accumulate in FP32. |
| Fused MLP | Use Liger's host TMA descriptors and forward autotuner for the gate and up projections. Reverse builds descriptors from raw pointers on device and differentiates the same projection and SiLU expression. Keep the activated result for the PyTorch down projection. Drop the two preactivation buffers. Pair BF16 or FP16 inputs with FP32 gradients. Cast back once after the TMA updates finish. |
| Embedding and rotary embeddings | Indices and angle tables are passive. Repeated IDs accumulate into a zeroed table. Differentiate rotary transforms with separate outputs. The rotated primal is unnecessary in the VJP. Pass the cotangents with `DuplicatedNoNeed.from_seed`, which preserves them across calls. |
| CE, KL, TVD, JSD, CE + TVD and their projected variants | For losses that emit a logits gradient in forward, use the row loss and its seed in one generated launch. Keep chunking, GEMMs and final scaling in the wrapper. Preserve the separate target and remaining mass in CE. Keep tied maxima differentiable in KL. Use `stop_gradient` for the cancelling CE shift. Reuse the forward student moment and normalizers for CE + TVD. Tile TVD over both rows and columns. |
| Vocabulary-parallel CE | Differentiate local row sums and target selection. The wrapper keeps all-reduces and seeds the local statistics using global normalizers. Save logits and per-row scalars instead of the FP32 matrix of exponentials. |
| GRPO and score centering | Mark the old policy and detached weighting terms passive. Token GRPO has one VJP and reuses the selected log probability to recover the tail mass with `-expm1(logp)`. Sequence GRPO first reverses clipping, sequence reduction and KL, then reverses selected log probabilities. The timed case uses token sampling. Score centering uses one normalizer. It detaches the weights and entropy while differentiating the sampled and top-k scores. |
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
python benchmarks/liger/probes.py guarded_load --check-replay
python benchmarks/liger/probes.py masked_load --check-replay
```

The probes use fast math on an NVIDIA RTX 5090 with Triton
`3.9.0+git5155a9a3` and PyTorch `2.12.0a0+git0d62256`. The first pass
used VTC `0.1.0.dev32` with Enzyme AD `0.0.10+vtc.0ad2f3d54.716ea82b7`.
VTC `0.1.0.dev33` used `0.0.10+vtc.fae117104.716ea82b7`. VTC
`0.1.0.dev34` uses `0.0.10+vtc.77c9f7192.716ea82b7`. The table records
the first two passes. Probe errors are maximum absolute differences
from PyTorch FP64.

| Probe | First observation | Result with dev33 |
| --- | --- | --- |
| `descriptor`, `device_descriptor` | Reverse classifies an active host descriptor as a scalar. | The host form still fails. Device descriptors pass with zero gradient error on a 16 × 16 square. |
| `device_rsqrt`, `native_rsqrt` | The CUDA `__nv_rsqrtf` call had no reverse rule. | Both pass. The CUDA call has error `3.08e-6` and `tl.rsqrt` has error `1.18e-6` or less. |
| `sigmoid`, `stable` | At 33 of 256 inputs the derivative of `x * tl.sigmoid(x)` was nonfinite. A bounded exponential fixed it. | Both the native and bounded versions now have finite derivatives with error below `1e-7`. |
| `dynamic`, `bounded`, `conditional` | A runtime trip count prevents a constant bound on temporary storage. A constant loop inside a data-dependent branch yields an unsupported tape value. | Both limitations remain. The unconditional constant loop passes with error below `5e-8`. Specialize known trip counts and move loops outside branches when valid. |
| `guarded_load`, `masked_load` | An immutable read inside a conditional in a loop was saved for reverse. | The guarded read uses 1,024 bytes of global scratch per program. Moving the read to loop scope with the same predicate as a mask uses zero. Both have zero gradient error. |

This last pattern matters for projected KL. The compensation branch
needed two tiles per iteration, one BF16 and one FP32. Saving 8,192
elements of each type per row used 24 MiB across 512 rows. Manual masking
dropped scratch from 49,184 to 32 bytes per row. With dev34 the
compiler can replay immutable loads under a matching loop guard. The
projected KL kernel again loads the compensation tiles inside the
conditional. Both probes use zero global scratch, check the active
branch against FP64 and return zero for the skipped branch even with
NaNs in its inactive elements.

The MLP now works through the `device_descriptor` path. A rank-two
`TensorDescriptor` argument from the host expands into the descriptor,
two sizes and two strides. The VTC binder expects one activity for each
Triton argument, so active host descriptors still need a calling
convention for the extra metadata. Building the descriptors inside
the primal leaves the launch ABI as ordinary pointers.

Two dev33 compiler changes help with those device descriptors. Reverse reloads
eligible immutable input tiles without saving them per loop iteration.
It can also omit writes to a dead output if all views of its base are
write-only. For a single assignment it can read the original seed directly.
The repeated-store test still requires a private copy so the second
assignment consumes the seed only once. In the dev33 BF16 MLP
projection with FP32 input copies, omitting the output reduced the incremental PyTorch peak from
4.75 to 4.25 MiB. All three gradient errors were below 0.18% relative L2.

The same seed API applies to rotary embeddings. If the compiler proves
the primal argument unused, its address can overlap the seed. VTC still
copies when a live argument overlaps or the derivative modifies the seed.
In the RoPE trial with separate outputs, borrowing Q and K saves two
copies totaling 20 MiB. The peak fell from 80 to 60 MiB, the same
peak as the initial translation.

### Interfaces exercised in dev34

* **Detach a use.** `vtc.stop_gradient(v)` is the identity in the primal.
  In a VJP or JVP it blocks the derivative of that particular use. CE
  can form the maximum and exponentials from one load. A `Const` alias
  had made the input appear to overlap a second argument.
* **Reuse a value.** `vtc.saved_value(expr, saved)` promises that `saved`
  equals `expr` for this invocation. The reverse pass uses the supplied
  value and differentiates `expr`. Ordinary forward and JVP calls use
  `expr`. The caller must preserve the input, specialization and precision.
  This creates no tape. It works alongside `saved_output_args`, which
  names output buffers already filled by the caller.
* **Control gradient precision.** On CUDA, `vtc.Duplicated(x, dx)` can
  pair an FP16 or BF16 input with an FP32 gradient in the default
  reverse pipeline. The tensors need matching sizes and strides and
  disjoint storage. Output seeds and forward tangents retain the primal
  dtype. See the [fixed-tile MLP comparison](performance.md#tensorcorereduce-and-mlp-precision).
* **Tune a derivative.** Apply `vtc.autodiff` or `vtc.fwddiff` to a
  Triton autotuner over a JIT function. Trials use private copies of
  writable derivative buffers. Input gradients still need caller
  initialization before an independent launch. Keep Triton's reset
  and restore hooks for modified primals. The expert GEMMs and Dynamic
  Tanh use smaller reverse search spaces than their forward kernels.

For token GRPO, let `t` be the selected logit, `t0` its detached value,
`s` the fixed shift, `nll = s - t0` and `tail = sum(exp(x_j - s), j != t)`.
The loss can be written as

```text
nll + log(exp(-nll) + tail * exp(t0 - t))
```

At the saved row, the exponent `t0 - t` is zero and the argument of the
logarithm is one. The forward selected log probability gives the
non-target mass as `-expm1(-nll)`. These identities let VTC remove
reductions and retain the derivative through both the target and the
other logits. CE + TVD also reuses the probability-weighted sign sum
from forward, with a zero subgradient at ties. These are changes to the
differentiated primal, with no hand-coded backward.

## Correctness evidence

[Dev35](performance.md#dev35-normalization-follow-up) pairs VTC
`0.1.0.dev35` with `enzyme-ad==0.0.10+vtc.315893296.716ea82b7`.
Both implementations passed the full set of 37 BF16 cases. We also
checked 17 × 257 inputs with FP16 and FP32 for GEGLU, LayerNorm,
RMSNorm and fused-add RMSNorm. That covers 127 BF16 tensors and
15 tensors per smaller run on each side. Each implementation was
checked independently against CPU FP64 and rerun with zero cotangents.

```sh
LIGER_FUSED_MOE_AUTOTUNE=0 python run-benchmark.py liger --full --check-only --dtype bf16
for dtype in fp16 fp32; do
    python run-benchmark.py liger --check-only --dtype "$dtype" --small \
        --op geglu --op layer_norm --op rms_norm --op fused_add_rms_norm
done
```

With the dev34 wheels, both implementations passed **37 cases per run**.
Each run checks 127 tensors per implementation against CPU FP64. This
gives 762 comparisons before extra boundary checks and the second
backward with zero cotangents. The table gives the largest relative L2
error observed for any individual output or gradient in each run.

| Run | Liger | VTC | Largest VTC error |
| --- | ---: | ---: | --- |
| Representative BF16 | 0.0111 | 0.00452 | Attention residual weight gradient |
| Small FP16 | 0.00248 | 0.000637 | Projected KL weight gradient |
| Small FP32 | 5.42e-6 | 2.50e-6 | mHC post-mixing coefficient gradient |

The FP32 run uses the [compact MLP option](README.md#run-from-the-repository-root)
on both sides. The BF16 and FP16 runs use the native MLP candidates.
The initial 36-function integration checked 122 tensors per side in
each run. Adding the MLP contributed one output and four gradients.

The full check used `LIGER_FUSED_MOE_AUTOTUNE=0` for both workers.
The operator suite also exercised the normal MoE tuner. Repeat the
three checks from the repository root with the installed dev34 wheels.

```sh
export LIGER_FUSED_MOE_AUTOTUNE=0
python run-benchmark.py liger --full --check-only --dtype bf16
python run-benchmark.py liger --full --check-only --dtype fp16 --small
python run-benchmark.py liger --full --check-only --dtype fp32 --small --compact-mlp
unset LIGER_FUSED_MOE_AUTOTUNE
```

### Targeted checks during dev34 development

Both arms must pass before the runner computes a ratio. The fork also
ran the following suites as each operator changed. Counts overlap.

* **Projection and activation.** The MLP passed 60 tests, including
  the FP64 projection check. The invalid TMA alignment was an expected
  failure. GEGLU passed 15 transformer tests and 19 kernel tests.
  Dynamic Tanh passed 27 cases. All 19 MoE tests passed with each
  tuner setting, as did four selected Mixtral tests with the new VJP.
* **Normalization.** All 60 LayerNorm cases and three new FP64 checks
  passed. RMSNorm passed 135 cases with eight expected failures.
  Fused-add RMSNorm passed 44 cases plus two unexpected passes.
  Added tests check streamed parameter gradients, optional arguments
  and both incoming gradients on the residual path.
* **Losses.** CE passed 322 cases across two runs split by memory use.
  Projected CE and backend tests passed 291 cases, projected KL passed
  96 and CE + TVD passed 28. TVD passed 200 cases including compiled
  calls. The 40 cases requiring 36 GB were skipped on this 32 GiB GPU.
* **Policies.** GRPO and selective log-softmax passed 193 cases with 17
  unsupported combinations skipped. Twelve additional FP64 checks
  covered sequence GRPO with explicit and implicit old policies and
  bias-corrected KL at vocabulary sizes 1,053 and 33,001 in BF16 and
  FP32. Score centering passed 117 tests on one GPU and the two-rank
  DTensor check on two GPUs. The four-rank case requires more devices.
* **Attention residuals.** All 34 cases passed. The 2.29-billion-element
  offset regression still checks the whole gradient. The fork frees
  the reference temporary earlier and checks finiteness in blocks of
  2,048 tokens to bound the temporary size.
* **Compiler and runner.** The compiler passed 114 Triton tests. The
  VTC suite passed 157 tests in both the editable install and an
  isolated wheel install. The benchmark tests passed 41 cases and
  five subtests. The reference checkout stayed frozen.

### Earlier integration checks through dev33

The original integration also covered these cases.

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
