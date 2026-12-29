"""Host launch for the dormant persistent HSTU definition at the reference pin."""

import torch
import triton
from generative_recommenders.ops.triton import triton_hstu_attention as hstu


class Persistent(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, offsets, targets, n, alpha, window, context, full, generated):
        batch = offsets.numel() - 1
        _, heads, dim = q.shape
        dv = v.size(-1)
        out = torch.empty_like(v)
        sms = torch.cuda.get_device_properties(q.device).multi_processor_count

        def grid(meta):
            # Visit at least two tiles per program when possible, even
            # for the small regression shapes on a large GPU.
            tiles = triton.cdiv(n, meta["BLOCK_M"]) * batch * heads
            return (min(sms, triton.cdiv(tiles, 2)),)

        hstu._hstu_attn_fwd_persistent[grid](
            Q=q,
            K=k,
            V=v,
            workspace_ptr=None,
            sort_by_length_indices=None,
            seq_offsets=offsets,
            num_targets=targets,
            Out=out,
            stride_qm=q.stride(0),
            stride_qh=q.stride(1),
            stride_kn=k.stride(0),
            stride_kh=k.stride(1),
            stride_vn=v.stride(0),
            stride_vh=v.stride(1),
            stride_om=out.stride(0),
            stride_oh=out.stride(1),
            alpha=alpha,
            Z=batch,
            AUTOTUNE_Z=hstu.prev_power_of_2(batch),
            H=heads,
            MAX_SEQ_LEN=n,
            AUTOTUNE_MAX_SEQ_LEN=hstu.autotune_max_seq_len(n),
            DimQ=dim,
            DimV=dv,
            DeltaSize=0,
            contextual_seq_len=context,
            max_attn_len=window,
            min_full_attn_seq_len=full,
            HAS_MULTIPLE_TARGETS=targets is not None,
            IS_DELTA_Q=False,
            ALLOW_TF32=torch.backends.cuda.matmul.allow_tf32,
            BLOCK_D_Q=dim,
            BLOCK_D_V=dv,
            HAS_CONTEXTUAL_SEQ_LEN=context > 0,
            HAS_MAX_ATTN_LEN=window > 0,
            HAS_MIN_FULL_ATTN_SEQ_LEN=full > 0,
            HAS_SORT_BY_LENGTH_INDICES=False,
            ENABLE_TMA=False,
            TMA_DESC_SIZE=128,
        )
        ctx.save_for_backward(q, k, v, offsets, targets)
        ctx.options = n, alpha, window, context, full, generated
        return out

    @staticmethod
    def backward(ctx, seed):
        q, k, v, offsets, targets = ctx.saved_tensors
        n, alpha, window, context, full, generated = ctx.options
        dest = tuple(torch.empty_like(a) for a in (q, k, v))
        args = (seed, q, k, v, *dest, offsets, targets, n, alpha, window, context, None)
        if generated:
            hstu._attention_backward(hstu._persistent_attention_vjp, *args, full)
        else:
            hstu.triton_hstu_attention_bwd(*args, False, 0, full)
        return (*dest, *(None,) * 8)
