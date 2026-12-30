"""Cross-check the observed CUDA specializations against the source ledger."""

import csv
from pathlib import Path
import re


def manifest():
    with Path(__file__).with_name("integrations.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    lookup = {entry["op"]: entry for entry in rows}
    if len(lookup) != len(rows):
        raise ValueError("Duplicate operator in integrations.csv")
    return lookup


def definition(launch):
    # A generated pointwise kernel appends its materialized rank.
    return re.sub(r"_kernel_rank_\d+$", "", launch["kernel"])


def verify_dispatch(entry, row):
    """A numerically correct special case can still launch a different kernel."""
    if row["phase"] != entry["phase"] or row["op"] != entry["op"]:
        raise ValueError("Wrong derivative for the selected operator")
    primals = [s.rsplit(":", 1)[-1] for s in entry["primal"].split("|")]
    primal = primals[0]
    handwritten = {s.rsplit(":", 1)[-1] for s in entry["handwritten"].split("|")}
    generated = row["arm"] == "vtc"
    if not generated and row["op"] in ("multi_margin", "multi_margin_mean"):
        if [k["warps"] for k in row["derivative"]] != [1]:
            raise RuntimeError(
                "The multi-margin reference requires one warp for store ordering"
            )
    if row["phase"] == "forward_backward":
        manual = [
            x.rsplit(":", 1)[-1]
            for x in entry["handwritten"].split("|")
            if not x.startswith("@")
        ]
        # The last primal is computed together with its derivative.
        # Other stages precede that launch and are reversed afterward.
        expected = (
            primals[:-1] + ["revdiffe" + n for n in reversed(primals)]
            if generated
            else primals + manual
        )
        if row["op"] in ("ctc_rolling", "ctc_full") and not generated:
            expected = [primals[0], "_ctc_loss_forward_kernel", *manual]
        launches = [definition(x) for x in row["joint"]]
        if launches != expected:
            raise RuntimeError(f"Wrong joint sequence {launches}, expected {expected}")
        return
    if row["phase"] == "forward_jvp":
        launches = [definition(k) for k in row["joint"]]
        if generated:
            forward, derivatives, prefix = [], launches, "fwddiffe"
        else:
            forward, derivatives, prefix = launches[:1], launches[1:], ""
    else:
        forward = [definition(k) for k in row["forward"]]
        derivatives = [definition(k) for k in row["derivative"]]
        prefix = "revdiffe"
        if row.get("diagonal_jvp"):
            if not generated or row["op"] != "special_gammainc":
                raise RuntimeError("Unexpected JVP for a backward comparison")
            prefix = "fwddiffe"
    if (
        row["op"].startswith(
            (
                "ctc_",
                "sdpa",
                "flash_",
                "matrix_exp_",
                "csr_",
                "sparse_addmm_",
                "sampled_addmm_",
                "euclidean_dist",
            )
        )
        and not generated
    ):
        sequence = [k.rsplit(":", 1)[-1] for k in entry["handwritten"].split("|")]
        if derivatives != sequence:
            raise RuntimeError(f"Wrong matrix activity or launch order {derivatives}")
    if (
        row["op"].startswith(
            (
                "conv_tbc_",
                "cudnn_residual_",
                "cudnn_relu_",
                "thnn_",
                "transpose2d_",
                "transpose1d_",
                "transpose3d_",
                "cudnn_transpose_",
                "cudnn_conv_",
                "im2col3d_",
                "convolution_",
                "im2col_",
                "override_",
                "depthwise3d_",
                "nnpack_",
                "sct2d_",
                "slow_conv_",
                "dilated2d_",
                "dilated3d",
            )
        )
        and not generated
    ):
        ordered = [k.rsplit(":", 1)[-1] for k in entry["handwritten"].split("|")]
        if derivatives != ordered:
            raise RuntimeError(f"Wrong convolution backward order {derivatives}")
    if row["op"].startswith("conv_tbc_") and forward != primals:
        raise RuntimeError(f"Wrong time-major convolution grid {forward}")
    if row["op"].startswith("rnn_tanh_packed_"):
        count = 3 if row["op"].endswith("_ragged") else 1
        if forward != ["rnn_tanh_copy_3d_kernel"] + [primal] * count:
            raise RuntimeError(
                f"Wrong packed hidden initialization or step count {forward}"
            )
        if generated and derivatives != [prefix + primal] * count:
            raise RuntimeError(f"Missing packed pullback {derivatives}")
    if row["op"].startswith(("embedding_bag_", "rnn_tanh_")) and not generated:
        ordered = [k.rsplit(":", 1)[-1] for k in entry["handwritten"].split("|")]
        if derivatives != ordered:
            raise RuntimeError(f"Wrong ragged or recurrent activity {derivatives}")
    if row["op"] == "transpose2d_scatter":
        if forward != ["_conv_transpose2d_scatter_init_kernel", primal]:
            raise RuntimeError(
                f"Expected constant initialization before scatter, got {forward}"
            )
    if row["op"] == "transpose2d_static" and forward != [primal] * 4:
        raise RuntimeError(f"Expected four residue classes, got {forward}")
    if row["op"].startswith("sparse_softmax_"):
        if row["op"].startswith("sparse_softmax_dense"):
            expected = ["_bw_dense_kernel"] * 2
        else:
            expected = ["_bw_group_kernel", "_bw_write_kernel"]
        if not generated and derivatives != expected:
            raise RuntimeError(f"Wrong sparse softmax backward sequence {derivatives}")
        if len(primals) == 2:
            maximum = primals[0].replace("_sum", "_max")
            if forward != [maximum] + primals:
                raise RuntimeError(f"Wrong sparse scatter launches {forward}")
            if generated and (
                [definition(k) for k in row["recomputation"]] != forward[:2]
                or derivatives != [prefix + p for p in reversed(primals)]
            ):
                raise RuntimeError(
                    "Missing maximum replay or wrong sparse softmax VJP order"
                )
            return
    if row["op"].startswith("ldexp_inplace") and "complex" in row["op"]:
        pair = ["_copy_kernel", "_copy_kernel"]
        split = [
            "_copy_kernel" if "integral" in row["op"] else "_flat_copy_kernel",
            "zeros_kernel",
        ]
        float_exponent = [] if "integral" in row["op"] else split
        manual = entry["handwritten"].rsplit(":", 1)[-1]
        if forward != pair + float_exponent + [primal] + pair or derivatives != (
            [prefix + primal] if generated else pair + split + [manual] + pair
        ):
            raise RuntimeError(
                f"Unexpected overwritten complex scale {forward}, {derivatives}"
            )
        return
    if row["op"].startswith("ldexp_complex"):
        sequence = [
            "_copy_kernel",
            "_copy_kernel",
            "_flat_copy_kernel",
            "zeros_kernel",
            primal,
            "_copy_kernel",
            "_copy_kernel",
        ]
        if forward != sequence or derivatives != (
            [prefix + primal] if generated else sequence
        ):
            raise RuntimeError(
                f"Unexpected complex scale dispatch {forward}, {derivatives}"
            )
        return
    if not generated and row["op"] in (
        "scatter_reduce_mean_2d",
        "scatter_reduce_mean_nd",
    ):
        # The frozen forward divides the sum by its count with ATen.
        if forward != [primal] or derivatives != ["reduce_stats", "reduce_src"]:
            raise RuntimeError(f"Wrong mean scatter sequence {forward}, {derivatives}")
        return
    if not generated and row["op"] in (
        "scatter_reduce_scalar",
        "scatter_reduce_gather",
        "scatter_reduce_prod_scan",
    ):
        if derivatives != ["reduce_stats", "reduce_src"]:
            raise RuntimeError(f"Wrong scatter reduction sequence {derivatives}")
    if row["op"] == "scatter_set" and not generated:
        if derivatives != ["_copy_kernel", "gather_kernel", "gather_kernel"]:
            raise RuntimeError(f"Wrong scatter overwrite sequence {derivatives}")
    if row["op"].startswith("topk_"):
        extra = [] if "merge" not in row["op"] else [primal.replace("stage2", "stage1")]
        if forward != extra + [primal]:
            raise RuntimeError(f"Wrong topk order selection {forward}")
        if not generated and derivatives != [
            "zeros_kernel",
            "_copy_value",
            "_scatter_jit_function",
        ]:
            raise RuntimeError(f"Wrong topk manual launches {derivatives}")
    if not generated and row["op"] in (
        "cumprod_blocks",
        "prod_inner",
        "prod_non_inner",
        "prod_rows",
        "prod_full",
    ):
        if forward[:2] != ["_partials", "_finish"]:
            raise RuntimeError(f"Missing saved zero counts {forward}")
        forward = forward[2:]
    if not generated and row["op"] in (
        "std_inner",
        "std_non_inner",
        "std_axes",
        "std_full",
    ):
        expected_prefix = {
            "std_inner": ["_std_mean_row_kernel"],
            "std_non_inner": ["_std_mean_non_inner_kernel"],
            "std_axes": ["_std_mean_strided_kernel"],
            "std_full": ["_std_mean_row_kernel"],
        }[row["op"]]
        if row["op"] == "std_full" and row["config"] == "dense":
            real_map = (
                "_std_mean_global_welford_map_kernel"
                if row["dtype"] in ("fp32", "float32")
                else "_std_mean_global_map_kernel"
            )
            expected_prefix = [real_map, "_std_mean_global_finish_kernel"]
        if forward[: len(expected_prefix)] != expected_prefix:
            raise RuntimeError(f"Missing preparation of saved means {forward}")
        forward = forward[len(expected_prefix) :]
    if row["op"] == "index_add_unique":
        if forward != [
            "_index_add_inplace_unique_indices",
            "_index_add_inplace_unique_update",
        ]:
            raise RuntimeError(f"Unexpected index_add_ forward {forward}")
        if generated and [definition(k) for k in row["recomputation"]] != forward[:1]:
            raise RuntimeError("Expected replay of only the ownership map")
    if row["op"] == "nested_mask" and forward != [
        "_nested_tensor_from_mask_lengths_kernel",
        "_nested_tensor_from_mask_offsets_kernel",
        "_nested_tensor_from_mask_compact_kernel",
    ]:
        raise RuntimeError(f"Unexpected mask preprocessing {forward}")
    if row["op"] == "index_fill_value" and forward != [
        "index_fill_copy_kernel",
        "index_fill_contiguous_kernel",
    ]:
        raise RuntimeError(f"Unexpected index_fill path {forward}")
    if not generated and row["op"].startswith("index_fill"):
        sequence = [k.rsplit(":", 1)[-1] for k in entry["handwritten"].split("|")]
        if derivatives != sequence:
            raise RuntimeError(f"Unexpected index_fill gradient {derivatives}")
    if row["op"].startswith(("masked_select", "masked_scatter")):
        passive = []
        initial = []
        if row["op"].startswith("masked_select") and row["op"] != "masked_select":
            passive = ["mask_part_sum_kernel"]
        if row["op"] in (
            "masked_scatter_rows",
            "masked_scatter_sparse",
            "masked_scatter_checked_rows",
        ):
            passive = ["_masked_scatter_tile_counts", "scan_part_sum_kernel"]
        if row["op"] in ("masked_scatter_small", "masked_scatter_sparse"):
            initial = ["_copy_value"]
        if forward != initial + passive + primals:
            raise RuntimeError(f"Wrong mask dispatch {forward}")
        if generated and [definition(k) for k in row["recomputation"]] != passive:
            raise RuntimeError("Missing mask prefix replay")
        if not generated and derivatives != [
            k.rsplit(":", 1)[-1] for k in entry["handwritten"].split("|")
        ]:
            raise RuntimeError(f"Wrong manual mask VJP {derivatives}")
    if row["op"] == "put_source" and forward != [
        "put_flat_copy_kernel",
        "put_scatter_kernel",
    ]:
        raise RuntimeError(f"Unexpected initialization or scatter {forward}")
    if row["op"] == "as_strided_scatter":
        if forward != [
            "_copy_storage_kernel",
            "_as_strided_owner_kernel",
            "_as_strided_scatter_kernel",
        ]:
            raise RuntimeError(f"Wrong strided write path {forward}")
        if generated and [definition(k) for k in row["recomputation"]] != [
            "_as_strided_owner_kernel"
        ]:
            raise RuntimeError("Missing replay of the passive ownership calculation")
    if row["op"] in ("diagflat_complex", "diagflat_scatter"):
        if forward != ["_diagflat_zero_kernel", "_diagflat_scatter_kernel"]:
            raise RuntimeError(f"Wrong diagonal initialization {forward}")
    if row["op"] == "nanmean_staged" and not generated:
        prep = ["_masked_parts", "sum_kernel_1", "sum_kernel_2"]
        if forward[: len(prep)] != prep:
            raise RuntimeError(f"Missing saved mask and count preparation {forward}")
        forward = forward[len(prep) :]
    if not generated and row["op"] in (
        "diagonal_scatter",
        "cudnn_affine_split",
        "batch_stats",
        "batch_stats_multi",
        "cudnn_bn_large_double",
        "batch_no_update_split",
        "te_rmsnorm",
        "te_rmsnorm_tall",
        "te_rmsnorm_loop",
        "instance_multiline_affine",
        "instance_row_affine",
        "instance_loop_affine",
        "group_norm_large",
        "native_group_norm_large",
        "layer_row_large",
        "post_layer_norm_loop_all",
    ):
        expected = [s.rsplit(":", 1)[-1] for s in entry["handwritten"].split("|")]
        if derivatives != expected:
            raise RuntimeError(f"Wrong normalization stages {derivatives}")
    if not generated and row["op"] in {
        "batch_elemt",
        "batch_eval",
        "batch_norm",
        "batch_update",
        "batch_functional",
        "batch_update_fused",
        "batch_update_split",
    }:
        pair = [s.rsplit(":", 1)[-1] for s in entry["handwritten"].split("|")]
        wanted = pair[0 if row["dtype"] == "fp32" else 1]
        if derivatives != [wanted]:
            raise RuntimeError(
                f"Expected {wanted} for batch normalization, observed {derivatives}"
            )
    if not generated and row["op"].startswith("linear"):
        expected = [
            "mm_kernel_general",
            "mm_kernel_general",
            "sum_dim_kernel_non_inner",
        ]
        if derivatives != expected:
            raise RuntimeError(
                f"Expected linear input, weight and bias VJPs, observed {derivatives}"
            )
    if not generated and (
        row["op"]
        in ("ger", "ger_complex", "gru_cell_bias", "gru_cell_large", "lstm_cell_bias")
        or row["op"].startswith("cross")
    ):
        ordered = [s.rsplit(":", 1)[-1] for s in entry["handwritten"].split("|")]
        if derivatives != ordered:
            raise RuntimeError(f"Wrong vector derivative order {derivatives}")
    if row["op"] == "adaptive_max_pool3d_depth_spatial":
        if forward != primals + ["_merge_outd1_indices_kernel"]:
            raise RuntimeError(f"Wrong adaptive pooling index merge {forward}")
        forward = forward[:-1]
    if row["op"] in ("ml_forward", "ml_forward_mean", "ml_forward_tiles"):
        validation = [
            "_clear_membership_kernel",
            "_build_is_target_kernel",
            "_reduce_invalid_flags_kernel",
            "_membership_to_output_kernel",
        ]
        if forward[: len(validation)] != validation:
            raise RuntimeError(f"Unexpected membership validation {forward}")
        forward = forward[len(validation) :]
    if row["op"].startswith("matrix_exp_staged"):
        schedule = ["_matrix_exp_norm_kernel", *primals]
        if forward != schedule:
            raise RuntimeError(f"Wrong matrix exponential schedule {forward}")
        if generated and (
            [definition(k) for k in row["recomputation"]] != schedule
            or derivatives != [prefix + k for k in reversed(primals)]
        ):
            raise RuntimeError("Missing T18 replay or wrong matrix stage order")
        return
    if row["op"].startswith("flash_"):
        if (
            generated
            and len(primals) == 2
            and [definition(k) for k in row["recomputation"]] != primals[:1]
        ):
            raise RuntimeError("Missing split-KV replay")
        if not row["op"].startswith("flash_packed") or generated:
            if forward != primals:
                raise RuntimeError(f"Wrong FlashAttention forward {forward}")
    if row.get("software", {}).get("flaggems_ops"):
        expected = (
            [prefix + primal]
            if generated
            else [s.rsplit(":", 1)[-1] for s in entry["handwritten"].split("|")]
        )
        if derivatives != expected:
            raise RuntimeError(
                f"Wrong registered primitive sequence {derivatives}, expected {expected}"
            )
    if row["op"].startswith(("cumsum_", "cumprod_")) and row["op"].endswith("_long"):
        if not generated and derivatives != [
            s.rsplit(":", 1)[-1] for s in entry["handwritten"].split("|")
        ]:
            raise RuntimeError(f"Unexpected scan backward order {derivatives}")
    if len(primals) > 1:
        if forward != primals:
            raise RuntimeError(f"Wrong forward sequence {forward}")
        if generated:
            replayed = [definition(k) for k in row["recomputation"]]
            if replayed != primals[: len(replayed)] or derivatives != [
                prefix + p for p in reversed(primals)
            ]:
                raise RuntimeError(
                    f"Wrong replay or pullback order {replayed}, {derivatives}"
                )
            return
    if row["op"].startswith("flash_packed") and not generated:
        if forward != ["flash_fwd_kernel"] * 2:
            raise RuntimeError(f"Wrong packed saved-state preparation {forward}")
        return  # The exact handwritten derivative order was checked above.
    if forward and primal not in forward:
        raise RuntimeError(f"Expected primal {primal}, observed {forward}")
    expected = {prefix + primal} if generated else handwritten
    if not derivatives or set(derivatives) - expected:
        raise RuntimeError(
            f"Expected derivative of {primal} in {expected}, observed {derivatives}"
        )
