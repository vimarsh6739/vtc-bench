# NeMo Speech kernel inventory

The frozen [Speech revision](https://github.com/NVIDIA-NeMo/Speech/tree/f7475d248b74d24d84f6304e2ae7d839e979d884)
has **39 distinct launchable Triton kernels**. Of these, **10 training primals**
have handwritten derivatives, 15 more kernels implement their backward paths,
13 are auxiliary or inference kernels, and one is test-only. No handwritten
JVP or joint primal/JVP kernel was found. A merged autograd function can call
several kernels. The unit counted here is a Triton definition.

I searched all 2,712 tracked files for Triton imports, decorators, language
operations, generated code and launches, then inspected call sites. There
are 77 JIT definitions at 77 source locations, including 32 inlined helpers
and 45 entries. Six entries are repeated verbatim in both EasyMagpie trees.
The two files have identical bytes. Counting those copies once gives 39
entries (38 in production) or 71 definitions including helpers. Different
tilings, branches, data types and length masks do not increase these counts.

## Ten training primals

Paths below are relative to [nemo/collections/asr/parts](https://github.com/NVIDIA-NeMo/Speech/tree/f7475d248b74d24d84f6304e2ae7d839e979d884/nemo/collections/asr/parts).
Line numbers refer to the frozen files. “One” means one handwritten Triton
reverse launch for one primal. CUDA fills, casts, and PyTorch reductions
are additional work and must be accounted for separately.

| Case | Primal kernel | Handwritten backward | Status and comparison scope |
| --- | --- | --- | --- |
| rnnt-kl | `turbo_transducer/rnnt_consistency_triton.py:24` · `_kl_div_fwd_kernel` | `_kl_div_bwd_kernel` | [Validated](https://github.com/vimarsh6739/Speech/commit/c256b447896c3b8c6c9c1129e8f48104b22eb9e3). One. Symmetric KL detaches the target in each direction. The shared logits buffer already contains a gradient in the composite path. |
| rnnt-logprobs | `turbo_transducer/rnnt_logprobs_triton.py:27` · `_rnnt_logprobs_fwd_kernel` | `_rnnt_logprobs_bwd_kernel` | [Validated](https://github.com/vimarsh6739/Speech/commit/4f0503167eece52a4bc606f6755d9f0874fc5999). One. Target and blank scores have independent seeds. Shifted log-sum-exp is saved. The clamp is an optional training policy. |
| rnnt-loss | `turbo_transducer/rnnt_loss_triton.py:34` · `_rnnt_fwd_kernel` | `_rnnt_bwd_kernel` | [Validated](https://github.com/vimarsh6739/Speech/commit/1e648355116ad30db7aba0071527ef124c8370fc). One diagonal recurrence. The original reads its own alpha table after a barrier. FastEmit reweights only the target gradient. |
| ctc | `triton/ctc_loss.py:227` · `_alpha_kernel` | `_beta_grad_kernel` | Pending. One. Dynamic frame count and repeated labels. NeMo exposes a **logit** gradient for a log-probability input. |
| subsampling | `triton/subsampling.py:149` · `_forward_kernel` | `_backward_kernel` | Pending. One. Mel input is constant. Four trainable parameters, two packed tap layouts, and a PyTorch merge. |
| depthwise | `triton/depthwise_conv.py:126` · `_forward_kernel` | `_input_grad_kernel`, `_weight_grad_kernel` | Pending. Two launches. Overlapping windows and shared parameter reductions. |
| packed-depthwise | `triton/packed_depthwise_conv.py:80` · `_window_kernel` | Same kernel with `FLIP=True`, then `_filter_grad_kernel` | Pending. Two launches plus a split reduction. Higher-order gradients reuse the custom ops. Check determinism. |
| rel-pos | `triton/rel_pos_attention.py:627` · `_forward_kernel` | `_delta_kernel`, `_dkv_kernel`, `_dq_kernel` | Pending. Three launches plus positional GEMMs. Ragged key loop, dropout replay and FP32 position gradient. |
| rnnt-joint | `turbo_transducer/rnnt_joint_fused_vocab_triton.py:137` · `_rnnt_joint_fused_vocab_fwd_triton_kernel` | `_rnnt_joint_fused_vocab_bwd_triton_kernel` or `_rnnt_joint_fused_vocab_bwd_grad_logits_triton_kernel` | Pending. One atomic launch or chunked logits plus GEMMs. Pruning, descriptor and precision modes. |
| rnnt-joint-kl | `turbo_transducer/rnnt_joint_fused_vocab_consistency_triton.py:158` · `_rnnt_joint_fused_vocab_consistency_fwd_triton_kernel` | `_rnnt_joint_fused_vocab_consistency_bwd_triton_kernel` or `_rnnt_joint_fused_vocab_consistency_bwd_grad_logits_triton_kernel` | Pending. Same two schedules with paired teacher and student and detached KL targets. |

`k2/rnnt_logprobs_triton.py` is a compatibility wrapper. The log-probability
plus KL autograd function launches both underlying primals. The loss from
logits composes log-probabilities and the lattice loss. None defines another
primal. Packed convolution uses the same definition in both directions.

## Entries without a handwritten derivative

| Source | Kernel definitions | Reason |
| --- | --- | --- |
| `submodules/ngram_lm/ngram_lm_triton.py` | `ngram_advance_triton_kernel`, `ngram_multi_advance_triton_kernel` | Decoding state traversal and score lookup, no training backward. |
| `triton/packed_dropout.py` | `_pack_mask`, `_unpack_mask` | Boolean and byte mask codec. PyTorch owns both native dropout and its backward. |
| `triton/packed_rotary.py` | `_packed_rotary` | Inference only. `_can_fuse_packed_rope` explicitly excludes grad-enabled calls. |
| `turbo_transducer/rnnt_joint_fused_vocab_triton.py` | `_select_pruning_starts_kernel`, `_copy_pruned_hidden_kernel` | Discrete selection from scores and a gather for the chunked backward. Neither has its own derivative. |
| `tools/easymagpie_vllm_omni_v{1,2}/easymagpie_vllm_omni/codec/kernels.py` | `_packed_half_snake_kernel`, `_gather_packed_state_inputs_kernel`, `_pack_causal_conv_output_kernel`, `_packed_causal_conv1d_kernel`, `_update_packed_state_kernel`, `_packed_causal_deconv1d_kernel` | Serving kernels. Some have differentiable arithmetic but neither version provides a derivative to replace. |
| `tests/collections/asr/test_packed_attention.py:46` | `_keep_mask_kernel` | Test-only reconstruction of a Philox dropout mask. |

## Inlined helpers

These 32 functions have no independent launch. Their arithmetic is included
in the parent kernel when active.

| File stem | Definitions |
| --- | --- |
| ctc_loss | `_logsumexp3`, `_extended_labels`, `_frame_log_probs` |
| depthwise_conv | `_decode_position`, `_load_tap`, `_load_input_at_tap` |
| packed_depthwise_conv | `_window_row`, `_filter_row` |
| packed_rotary | `_rotate` |
| rel_pos_attention | `_load_rows`, `_store_rows`, `_dot`, `_term_offsets`, `_keep` |
| subsampling | `_window_cells`, `_load_params`, `_load_window` |
| rnnt_joint_fused_vocab_triton | `_load_lattice_rows`, `_load_lattice_row_grads`, `_rnnt_grad_logits`, `_get_lattice_offsets` |
| rnnt_joint_fused_vocab_consistency_triton | `_online_exp_sums_update`, `_target_blank_logits`, `_target_blank_logits_matmul`, `_limit_logprobs`, `_paired_grad_logits`, `_has_excluded_rows`, `_load_targets_unmasked` |
| utils_triton | `log_add_exp`, `matmul`, `block_offsets_int64`, `load_rows_block` |

## Integration notes

### RNN-T consistency

The symmetric primal still computes half the product of the difference in
probabilities and the difference in log probabilities, summed over classes.
NeMo's PyTorch contract detaches each KL target. The VTC specialization
takes passive aliases of both logits for the probability weights. This
keeps a single reverse launch and the original forward rounding. The two
passive paths can repeat normalizations, a candidate for post-AD common
subexpression elimination after proving the alias relation. Asymmetric
KL needs only a constant teacher. The shared log-probability path omits
the fresh-zero promise and accumulates into both halves of one buffer.

The consistency tests and `TestRnntLogProbsWithConsistency` passed 51
tests on two RTX 5090s, including FP64 gradcheck, a new nonuniform and
zero-seed check, the memory bound and non-current-device execution.

### RNN-T log probabilities

The primal is unchanged. The reverse takes independent target and blank
seeds and the original shifted log-sum-exp. Masked, padded rows must have
zero gradient even on nonfinite intermediates. Both this and the lattice
use strong zero. The optional training clamp now acts on the final logit
gradient in place, costing an additional PyTorch launch when enabled.
The default timing has no clamp. Tests of the log probabilities, k2
compatibility API and RNN-T loss passed 115 cases including Numba
comparisons with NeMo's CUDA 12 dependency versions.

The standalone helper permits the target and blank to coincide. For that
edge case the original backward overwrites the blank contribution with
the target contribution. An FP32 probe gave +0.1553851 at the selected
logit versus -0.36336353 from FP64 autograd and -0.36336350 from VTC.
The difference equals the missing blank seed. Normal RNN-T training and
the runner use nonblank labels. To reproduce, run the fork regression
`test_rnnt_logprobs.py::TestRnntLogProbs::test_both_scores_select_the_same_class`
against each checkout. It compares to PyTorch and fails on the frozen
code. This is a caller-visible reference discrepancy.

### RNN-T lattice

The original alpha recurrence uses a global store, `tl.debug_barrier`
and a cross-warp read of the preceding diagonal. Its generated reverse
lost contributions nondeterministically for a 65 by 66 lattice. Run
`python benchmarks/nemo/repro/barrier.py` to isolate this without NeMo.
The one-warp control gives an exact inverse rotation. With four warps
one run missed 44 of 128 entries. Counts can vary. The generated IR
lacks an inter-iteration barrier between reverse scatter additions and
the next reads. This appears to be a synchronization issue in reverse
generation. The integrated primal carries the previous diagonal
directly through the loop and uses a masked register gather.

Both original empty and invalid exits now share a branch, preserving
the distinction between infinity and NaN. An unreachable terminal state
has infinite loss and zero gradient. The alpha table is still written
and returned. It is a passive saved output. The diagonal loop runs to
the same data-dependent length, explicitly capped at a power of two
covering the padded shape. The cast to 32 bits precedes the cap so the
compiler can bound scratch. The caller retains the target-only FastEmit
scaling. FP16 and BF16 scores are widened to the recurrence precision
before differentiation to keep FP32 gradient accumulation.

All 93 loss and pruning tests passed, including repeated multi-warp
checks in both directions, FastEmit, clamping and invalid lengths.
Against FP64 CPU autograd, the largest relative L2 error of the VTC
arm was 3.17e-7 across the two FP32 cases and 8.83e-16 on a 65 by 66
FP64 lattice. Both arms also passed FP16 and BF16.

To isolate two separate tape-lowering issues, run
`python benchmarks/nemo/repro/loop.py bounded` for the passing control.
With `unbounded` the compiler reports
`cannot prove a constant upper bound for Triton tape length`. This is a
documented limitation for GPU lengths. With `exits`, the same bounded
loop with two early returns fails to parse the generated MLIR with an
unregistered dialect. The lattice had residual Enzyme tape operations.
A nested conditional also produced `memref.cast ... unsupported use of a
Triton tape`. The explicit bound and single exit are caller workarounds.
Compiler opportunities include path-sensitive lowering of loop tapes
and a tighter scratch bound for ragged lengths.
