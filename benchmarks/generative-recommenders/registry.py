"""One entry per primal definition. Variants select different inputs/flags."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Op:
    source: str
    primal: str
    backward: tuple[str, ...]
    configs: tuple[str, ...] = ("default",)
    # A single reference launch can also return an identity by alias.
    single: bool = True
    # Some flags change which handwritten reductions the same primal uses.
    alternatives: tuple[tuple[str, tuple[str, ...]], ...] = ()

    setup: tuple[str, ...] = ()
    contract: str = "vjp"
    # Some FP8 wrappers call another module's non-quantized derivative.
    backward_source: str | None = None

    @property
    def paired(self):
        return self.contract != "forward-only-reference"

    def reference(self, config):
        return dict(self.alternatives).get(config, self.backward)


OPS = {
    "jagged-reverse": Op(
        "triton/triton_jagged_reverse.py",
        "_jagged_reverse_kernel",
        ("_jagged_reverse_kernel",),
        ("default", "padded"),
    ),
    "broadcast-add": Op(
        "triton/triton_jagged.py", "jagged_dense_broadcast_add_kernel", ("jagged_reduce_sum",)
    ),
    "concat": Op(
        "triton/triton_jagged.py", "concat_2D_jagged", ("split_2D_jagged",), ("default", "replace", "dense")
    ),
    "concat-prefix": Op(
        "triton/triton_jagged.py",
        "concat_2D_jagged_jagged_w_prefix",
        ("split_2D_jagged_jagged_w_prefix",),
        ("default",),
    ),
    "concat-multi": Op(
        "triton/triton_jagged.py",
        "concat_2D_jagged_multirow",
        ("split_2D_jagged_multirow",),
        ("default", "replace", "dense"),
    ),
    "concat-prefix-multi": Op(
        "triton/triton_jagged.py",
        "concat_2D_jagged_jagged_w_prefix_multirow",
        ("split_2D_jagged_jagged_w_prefix_multirow",),
        ("default",),
    ),
    "concat-lb": Op(
        "triton/triton_jagged_lb.py",
        "_concat_2D_jagged_jagged_lb_fwd",
        ("_concat_2D_jagged_jagged_lb_bwd",),
        ("default", "replace", "tile-search"),
    ),
    "split": Op(
        "triton/triton_jagged.py", "split_2D_jagged", ("concat_2D_jagged",), ("default", "dense", "skip-left")
    ),
    "split-prefix": Op(
        "triton/triton_jagged.py",
        "split_2D_jagged_jagged_w_prefix",
        ("concat_2D_jagged_jagged_w_prefix",),
        ("default", "skip-left"),
    ),
    "split-multi": Op(
        "triton/triton_jagged.py",
        "split_2D_jagged_multirow",
        ("concat_2D_jagged_multirow",),
        ("default", "dense", "skip-left"),
    ),
    "split-prefix-multi": Op(
        "triton/triton_jagged.py",
        "split_2D_jagged_jagged_w_prefix_multirow",
        ("concat_2D_jagged_jagged_w_prefix_multirow",),
        ("default", "skip-left"),
    ),
    "split-lb": Op(
        "triton/triton_jagged_lb.py",
        "_concat_2D_jagged_jagged_lb_bwd",
        ("_concat_2D_jagged_jagged_lb_fwd",),
        ("default", "skip-left", "tile-search"),
    ),
    "helion-split": Op(
        "triton/triton_jagged.py",
        "_helion_split_2d_jagged_kernel",
        ("concat_2D_jagged",),
        ("default", "skip-left"),
    ),
    "tensor-concat-multi": Op(
        "triton/triton_jagged_tensors.py",
        "concat_2D_jagged_multirow",
        ("split_2D_jagged_multirow",),
        ("default", "dense"),
    ),
    "tensor-concat": Op(
        "triton/triton_jagged_tensors.py",
        "_concat_2D_jagged",
        ("_split_2D_jagged",),
        ("default", "dense", "prefix"),
    ),
    "tensor-split-multi": Op(
        "triton/triton_jagged_tensors.py",
        "split_2D_jagged_multirow",
        ("concat_2D_jagged_multirow",),
        ("default", "dense", "skip-left"),
    ),
    "tensor-split": Op(
        "triton/triton_jagged_tensors.py",
        "_split_2D_jagged",
        ("_concat_2D_jagged",),
        ("default", "dense", "prefix"),
    ),
    "position": Op(
        "triton/triton_position.py",
        "_add_timestamp_position_embeddings_kernel",
        ("_add_embeddings_bwd_kernel", "_add_embeddings_bwd_kernel"),
        ("default", "sqrt", "interleaved", "no-targets"),
        single=False,
    ),
    "jagged-bmm": Op(
        "triton/triton_jagged.py",
        "jagged_dense_bmm_broadcast_add_kernel",
        ("jagged_dense_bmm_broadcast_add_kernel", "_jagged_jagged_bmm_reduce_sum"),
        ("default", "no-bias", "elementwise", "transposed", "split-k"),
        single=False,
        alternatives=(
            ("split-k", ("jagged_dense_bmm_broadcast_add_kernel", "_jagged_jagged_bmm_reduce_sum_splitk")),
        ),
    ),
    "addmm": Op(
        "triton/triton_addmm.py",
        "_addmm_fwd",
        (),
        ("default", "matrix", "transposed", "weight-only"),
        single=False,
    ),
    "aot-addmm": Op(
        "triton_aot/triton_addmm.py",
        "_addmm_fwd",
        (),
        ("default", "matrix", "transposed", "weight-only"),
        single=False,
    ),
    "addmm-tma": Op(
        "triton/triton_addmm.py",
        "_addmm_fwd_tma_persistent",
        (),
        ("default", "matrix", "multi-tile"),
        single=False,
    ),
    "layer-norm": Op(
        "triton/triton_layer_norm.py",
        "_layer_norm_fwd",
        ("_layer_norm_bwd_dx",),
        ("default", "padded", "wide"),
    ),
    "weighted-layer-norm": Op(
        "triton/triton_layer_norm.py",
        "_weighted_layer_norm_fwd",
        ("_weighted_layer_norm_bwd_dx", "_layer_norm_bwd_dwdb"),
        ("default", "swish", "traceable", "weight-only", "padded", "large-n"),
        single=False,
        alternatives=(("large-n", ("_weighted_layer_norm_bwd_large_n", "_layer_norm_bwd_dwdb")),),
    ),
    "rms-norm": Op(
        "triton/triton_layer_norm.py",
        "_weighted_rms_norm_fwd",
        ("_weighted_rms_norm_bwd", "_rms_norm_bwd_dwdb"),
        ("default", "silu", "padded", "wide", "weight-only"),
        single=False,
    ),
    "hstu-attention": Op(
        "triton/triton_hstu_attention.py",
        "_hstu_attn_fwd",
        ("_hstu_attn_bwd",),
        ("default", "targets", "context-window", "min-full", "sorted", "value-only", "head-128", "tma"),
    ),
    "hstu-persistent": Op(
        "triton/triton_hstu_attention.py",
        "_hstu_attn_fwd_persistent",
        ("_hstu_attn_bwd",),
        ("default", "context-window"),
        contract="dormant-grid-vjp",
    ),
    "ln-dropout-rng": Op(
        "triton/triton_hstu_linear.py",
        "_ln_mul_dropout_fwd_rng",
        ("_ln_mul_dropout_bwd_dx_du_rng", "_ln_mul_dropout_bwd_dwdb"),
        ("default", "concat", "u", "x", "rms", "replay"),
        single=False,
        setup=("_generate_random_mask",),
    ),
    "ln-dropout": Op(
        "triton/triton_hstu_linear.py",
        "_ln_mul_dropout_fwd",
        ("_ln_mul_dropout_bwd_dx_du", "_ln_mul_dropout_bwd_dwdb"),
        ("default", "concat", "u", "x", "rms", "replay", "fast", "eval"),
        single=False,
    ),
    "group-dropout": Op(
        "triton/triton_hstu_linear.py",
        "_group_norm_mul_dropout_fwd",
        ("_group_norm_mul_dropout_bwd_dx_du", "_group_norm_bwd_dwdb"),
        ("default", "concat", "silu", "replay", "eval"),
        single=False,
    ),
    "helion-dropout": Op(
        "triton/triton_hstu_linear.py",
        "_helion_ln_mul_dropout_fwd",
        ("_helion_ln_mul_dropout_bwd_dx_du", "_helion_ln_mul_dropout_bwd_dwdb"),
        ("default", "concat", "silu", "replay", "eval"),
        single=False,
    ),
    "swiglu": Op(
        "triton/triton_swiglu.py",
        "_swiglu_fwd_kernel",
        (),
        ("default", "transposed", "gate-only", "no-gate-grad"),
        single=False,
        contract="forward-only-reference",
    ),
    "fp8-row-scale": Op(
        "triton/triton_fp8.py",
        "_quantize_fp8_per_row_kernel",
        (),
        ("default", "transposed", "ties"),
        single=False,
        contract="forward-only-reference",
    ),
    "fp8-layer-norm": Op(
        "triton/triton_fp8.py",
        "_layer_norm_fp8_quantize_kernel",
        ("_weighted_layer_norm_bwd_dx", "_layer_norm_bwd_dwdb"),
        ("default", "tail", "weight-only"),
        single=False,
        backward_source="triton/triton_layer_norm.py",
    ),
    "fp8-addmm-surrogate": Op(
        "triton/triton_fp8.py",
        "_fp8_rowwise_addmm_kernel",
        (),
        ("default", "matrix", "no-fast-accum", "tail"),
        single=False,
        contract="full-precision-surrogate",
    ),
    "fp8-hstu-output": Op(
        "triton/triton_fp8.py",
        "_hstu_output_fp8_quantize_kernel",
        ("_ln_mul_dropout_bwd_dx_du", "_ln_mul_dropout_bwd_dwdb"),
        ("default", "dropout", "concat", "u", "x", "replay"),
        single=False,
        backward_source="triton/triton_hstu_linear.py",
    ),
}
