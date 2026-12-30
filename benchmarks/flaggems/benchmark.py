"""Compare the frozen FlagGems implementation with its VTC derivative."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from importlib.metadata import version
import json
import multiprocessing
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import traceback

if __package__:
    from .cases import OPS, make_case
    from .measurement import IncompleteTrace, evaluate
    from .dispatch import manifest, verify_dispatch
else:
    from cases import OPS, make_case
    from measurement import IncompleteTrace, evaluate
    from dispatch import manifest, verify_dispatch


ROOT = Path(__file__).resolve().parents[2]
DTYPES = {"fp64": "float64", "fp32": "float32", "fp16": "float16", "bf16": "bfloat16"}


FP64_ONLY = {
    "div_st_double",
    "div_ts_double",
    "fmod_ts_double",
    "ldexp_inplace_integral_complex_double",
    "ldexp_inplace_complex_double",
    "ldexp_inplace_double",
    "sgn_inplace_double",
    "hardtanh_inplace_double",
    "asinh_inplace_double",
    "arctanh_inplace_double",
    "atanh_inplace_double",
    "fused_dropout_1d_double",
    "fused_dropout_double",
    "experimental_trunc_double",
    "experimental_frac_double",
    "zeta_strided_double",
    "zeta_double",
    "lu_unpack_double",
    "lu_upper_double",
    "lu_lower_double",
    "matrix_exp_staged_double",
    "matrix_exp_sum_double",
    "matrix_exp_product_double",
    "matrix_exp_small_double",
    "matrix_exp_scalar_double",
    "ormqr_right_double",
    "ormqr_left_double",
    "ormqr_replay_double",
    "thnn_fma_joint_double",
    "thnn_fma_bias_double",
    "thnn_fma_weight_double",
    "thnn_fma_input_double",
    "im2col_joint_double",
    "sct2d_fma_joint_double",
    "sct2d_fma_bias_double",
    "sct2d_fma_weight_double",
    "sct2d_fma_input_double",
    "dilated2d_double",
    "slow_conv_fma_mask_joint_double",
    "slow_conv_fma_mask_bias_double",
    "slow_conv_fma_mask_weight_double",
    "slow_conv_fma_mask_input_double",
    "slow_conv_fma_joint_double",
    "slow_conv_fma_bias_double",
    "slow_conv_fma_weight_double",
    "slow_conv_fma_input_double",
    "sampled_addmm_joint_double",
    "sampled_addmm_bias_double",
    "csr_amax_double",
    "csr_mean_double",
    "sparse_sum_project_double",
    "sparse_sum_full_double",
    "sparse_sum_dense_double",
    "sparse_sum_rows_double",
    "sparse_log_pool_double",
    "sparse_log_dense_double",
    "sparse_log_wide_double",
    "sparse_softmax_payload_double",
    "sparse_softmax_dense_double",
    "psi_double",
    "psi_strided_double",
    "ldexp_double",
    "ldexp_complex_double",
    "median_global_double",
    "median_rows_double",
    "cudnn_bn_eval_double",
    "cudnn_bn_train_double",
    "cudnn_bn_large_double",
}
LOW_PRECISION_ONLY = {
    "square_half",
    "flash_split_causal",
    "flash_split_gqa",
    "flash_split",
    "flash_split_stage",
    "flash_packed_separate",
    "flash_packed_causal",
    "flash_packed_gqa",
    "flash_packed",
    "flash_separate",
    "flash_gqa",
    "flash_wide",
    "flash_causal",
    "flash_dense",
    "sdpa_wide",
    "transpose2d_static",
    "median_global_half",
    "median_sort",
    "median_rows_half",
    "median_strided_half",
    "vdot_staged",
    "scaled_softmax",
    "std_mean_full_half",
    *(k for k in OPS if k.startswith("hadamard_") and k.endswith("_native")),
}
FP32_ONLY = {
    "special_gammaln",
    "special_gammainc",
    "prelu_shared",
    "prelu_channels",
    "square",
    "absolute_complex",
    "cumprod_axis_long",
    "cumsum_axis_long",
    "cumprod_flat_long",
    "cumsum_flat_long",
    "cumprod_rows_long",
    "cumsum_rows_long",
    "cumprod_blocks",
    "cumsum_blocks",
    "put_inplace_complex",
    "renorm_norms_cubic",
    "renorm_norms_l1",
    "renorm_norms",
    "igammac_inplace",
    "ldexp_inplace_integral_complex",
    "ldexp_inplace_complex",
    "experimental_sinc_inplace",
    "experimental_exp_inplace",
    "zeta_strided",
    "zeta",
    "sub_real_complex",
    "sub_complex_real",
    "sub_complex",
    "turing_safe_softmax",
    "hopper_softmax",
    "lu_unpack",
    "lu_upper",
    "lu_lower",
    "ctc_rolling",
    "ctc_full",
    "cudnn_ctc",
    "ctc_concat",
    "ctc_loss",
    "sdpa_24",
    "sdpa_gqa",
    "sdpa_causal",
    "sdpa",
    "rnn_tanh_packed_dot_ragged",
    "rnn_tanh_packed_dot",
    "rnn_tanh_packed_vector_ragged",
    "rnn_tanh_packed_vector",
    "rnn_tanh_split",
    "rnn_tanh_projection",
    "rnn_tanh_dot",
    "rnn_tanh_vector",
    "matrix_exp_staged",
    "matrix_exp_sum",
    "matrix_exp_product",
    "matrix_exp_small",
    "matrix_exp_scalar",
    "ormqr_tile_right",
    "ormqr_tile_left",
    "ormqr_right",
    "ormqr_left",
    "ormqr_replay",
    "cudnn_residual_chain",
    "cudnn_residual_epilogue",
    "cudnn_relu_volume_joint",
    "cudnn_relu_volume_input",
    "cudnn_relu_image_joint",
    "cudnn_relu_image_input",
    "cudnn_relu_line_joint",
    "cudnn_relu_line_input",
    "cudnn_relu_chain",
    "cudnn_relu_epilogue",
    "cudnn_conv_joint",
    "cudnn_conv_filter",
    "thnn_dot_joint",
    "thnn_dot_bias",
    "thnn_dot_weight",
    "thnn_dot_input",
    "transpose2d_scalar",
    "transpose2d_holes",
    "transpose2d_scatter",
    "transpose2d_residue",
    "transpose2d_direct",
    "transpose2d_stride2",
    "transpose2d_pointwise",
    "transpose3d_joint",
    "transpose3d_bias",
    "transpose3d_weight",
    "transpose3d_input",
    "transpose1d_joint",
    "transpose1d_bias",
    "transpose1d_weight",
    "transpose1d_input",
    "cudnn_transpose_joint",
    "cudnn_transpose_weight",
    "cudnn_transpose_input",
    "cudnn_conv_large3d",
    "cudnn_conv_line",
    "cudnn_conv_volume",
    "cudnn_conv_split",
    "cudnn_conv_direct",
    "cudnn_conv_gemm",
    "cudnn_conv_depthwise",
    "im2col3d_joint",
    "im2col3d_bias",
    "im2col3d_weight",
    "im2col3d_input",
    "convolution_devolume_joint",
    "convolution_volume_joint",
    "convolution_linear_joint",
    "convolution_wide_joint",
    "convolution_wide_weight",
    "convolution_wide_input",
    "convolution_transpose_joint",
    "convolution_transpose_bias",
    "convolution_transpose_weight",
    "convolution_transpose_input",
    "convolution_direct_joint",
    "convolution_direct_bias",
    "convolution_direct_weight",
    "convolution_direct_input",
    "im2col_joint",
    "im2col_weight",
    "im2col_input",
    "override_mask_joint",
    "override_mask_bias",
    "override_mask_weight",
    "override_mask_input",
    "override_2d_input",
    "override_1d_input",
    "nnpack_joint",
    "nnpack_bias",
    "nnpack_weight",
    "nnpack_input",
    "sct2d_fma_joint",
    "sct2d_fma_bias",
    "sct2d_fma_weight",
    "sct2d_fma_input",
    "sct2d_dot_joint",
    "sct2d_dot_bias",
    "sct2d_dot_weight",
    "sct2d_dot_input",
    "dilated3d",
    "dilated2d_taps",
    "dilated2d_1x1",
    "slow_conv_dot_joint",
    "slow_conv_dot_bias",
    "slow_conv_dot_weight",
    "slow_conv_dot_input",
    "slow_conv_1x1_joint",
    "slow_conv_1x1_bias",
    "slow_conv_1x1_weight",
    "slow_conv_1x1_input",
    "euclidean_dist_wide",
    "euclidean_dist",
    "special_log_softmax_interior",
    "special_log_softmax_chunked",
    "special_log_softmax_large",
    "special_log_softmax_small",
    "special_sinc",
    "special_logit",
    "special_i0",
    "special_log1p",
    "sampled_addmm_joint",
    "sampled_addmm_right",
    "sampled_addmm_left",
    "sampled_addmm_bias",
    "sparse_addmm_values_csc",
    "sparse_addmm_joint",
    "sparse_addmm_values",
    "sparse_addmm_weight",
    "sparse_addmm_weight_csc",
    "sparse_addmm_col",
    "sparse_addmm_row",
    "sparse_addmm_scalar",
    "sparse_addmm_vector",
    "sparse_addmm_full",
    "csr_amin_weight",
    "csr_amax_values",
    "csr_amin",
    "csr_amax",
    "csr_mean_weight",
    "csr_mean_values",
    "csr_mean",
    "csr_sum_weight",
    "csr_sum_values",
    "csr_sum",
    "igammac",
    "sparse_sum_project",
    "sparse_sum_full",
    "sparse_sum_dense",
    "sparse_sum_rows",
    "sparse_log_pool_rank9",
    "sparse_log_pool",
    "sparse_log_ordered",
    "sparse_log_dense",
    "sparse_log_wide_outer",
    "sparse_log_wide",
    "sparse_softmax_payload",
    "sparse_softmax_scatter",
    "sparse_softmax_singletons",
    "sparse_softmax_runs",
    "sparse_softmax_dense",
    "ndtri",
    "ndtri_strided",
    "special_log_ndtr",
    "ldexp_complex",
    "ml_rows",
    "ml_tiles",
    "ml_forward_classes",
    "cummax_part",
    "cummax_part_abc",
    "cummin_part",
    "cummin_part_abc",
    "median_global",
    "median_rows",
    "median_strided",
    "vdot",
    "vdot_complex",
    *(k for k in OPS if k.startswith(("aten_pdist", "pdist")) or k == "cdist"),
    "grid_3d",
    "grid_3d_reflect",
    "masked_fill_complex",
    "masked_fill_complex_tensor",
    "put_complex",
    "diagflat_complex",
    "instance_eval",
    "std_mean_full",
    *(k for k in OPS if k.startswith("std_mean_") and k.endswith("_complex")),
    "hadamard_1d",
    "hadamard_2d",
    "cumsum_strided",
    "cumprod_rows",
    "cumprod_flat",
    "cumprod_axis",
    *(
        op
        for op in OPS
        if op.startswith(
            (
                "cross_complex",
                "mul_complex",
                "hopper_mul_head",
                "hopper_mul_plane",
                "hopper_mul_2d",
            )
        )
    ),
    "ger_complex",
    "linear_gemv",
    "linear_split",
    "linear_transpose",
}


def select_dtypes(ops, requested, config="tail"):
    available = {}
    skipped = {}
    for op in ops:
        if op == "bce_logits_both" and requested == "bf16" and config == "tail":
            skipped[op] = (
                "Frozen BF16 tail dx fails FP64. See precision_issues.py --op bce_logits_both"
            )
            continue
        if op == "nvidia_gelu" and requested in ("fp16", "bf16"):
            skipped[op] = (
                "Frozen CUDA erf expects FP32 or FP64. See precision_issues.py --op nvidia_gelu"
            )
            continue
        if op == "logsumexp_wide" and requested in ("fp16", "bf16"):
            skipped[op] = (
                "Frozen wide logsumexp dx exceeds FP64 limits on both profiles. "
                "See precision_issues.py --op logsumexp_wide"
            )
            continue
        if op == "sinc" and requested in ("fp16", "bf16"):
            skipped[op] = (
                "Frozen sinc backward exceeds FP64 limits. See precision_issues.py"
            )
            continue
        if op in ("put_bfloat", "index_add_bfloat"):
            if requested not in (None, "bf16"):
                skipped[op] = "BF16 uses a separate accumulator and cast kernel"
            else:
                available[op] = "bf16"
        elif requested == "bf16" and op == "index_add_dense":
            skipped[op] = "Use index_add_bfloat for staged BF16 index addition"
        elif requested == "bf16" and op == "put_add":
            skipped[op] = "Use put_bfloat for staged BF16 accumulation"
        elif op in FP64_ONLY:
            if requested not in (None, "fp64"):
                skipped[op] = "This kernel dispatch requires FP64"
            else:
                available[op] = "fp64"
        elif requested == "fp64":
            skipped[op] = "This case has no FP64 profile"
        elif requested == "bf16" and op.startswith("cudnn_bn_"):
            skipped[op] = "Requires FP16, FP32 or FP64"
        elif requested in ("bf16", "fp16") and op in FP32_ONLY:
            skipped[op] = "This kernel dispatch requires FP32"
        elif requested == "fp32" and op in LOW_PRECISION_ONLY:
            skipped[op] = "Supports FP16 and BF16 only"
        else:
            available[op] = requested or (
                "fp16" if op in LOW_PRECISION_ONLY else "fp32"
            )
    return available, skipped


def git(path, *args):
    return subprocess.check_output(["git", *args], text=True, cwd=path).strip()


# These modules get their Triton configurations only when the NVIDIA
# package selects its Hopper YAML. Use an isolated process for that import.
HOPPER_CONFIGS = {"hopper_sqrt"}


def run(op, arm, args):
    if op in HOPPER_CONFIGS:
        os.environ["ARCH"] = "9"
    checkout = ROOT / f"flaggems-{arm}"
    if not (checkout / ".git").exists():
        raise RuntimeError(
            "Run git submodule update --init -- flaggems-ref flaggems-vtc"
        )
    src = str(checkout / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
        # Avoid sharing generated modules and tuning databases between variants.
        cache = Path(os.environ.get("FLAGGEMS_CACHE_DIR", Path.home() / ".flaggems"))
        cache = cache / "vtc-bench" / arm
        if op in HOPPER_CONFIGS:
            cache = cache / "hopper"
        os.environ["FLAGGEMS_CACHE_DIR"] = str(cache)
        # Custom operators share qualified names but can have different
        # gradient strides and fake implementations across the two trees.
        inductor = Path(os.environ.get("TORCHINDUCTOR_CACHE_DIR", cache / "inductor"))
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(inductor / "vtc-bench" / arm)
    import torch
    import flag_gems

    if Path(flag_gems.__file__).resolve().parents[1] != Path(src):
        raise RuntimeError(f"Unexpected FlagGems import: {flag_gems.__file__}")
    torch.set_num_threads(min(6, torch.get_num_threads()))
    torch.manual_seed(args.seed)
    device = torch.cuda.get_device_properties(torch.cuda.current_device())
    dtype_key = select_dtypes([op], args.dtype)[0][op]
    dtype = getattr(torch, DTYPES[dtype_key])
    generated = arm == "vtc"
    import triton

    with torch.cuda.stream(torch.cuda.Stream()), triton.knobs.language.scope():
        if op.startswith(("rnn_tanh_", "sdpa")):
            # The original weight-gradient kernels leave precision implicit.
            triton.knobs.language.fp32_default = "ieee"
        case = make_case(op, args.config, dtype, generated)
        enabled = getattr(case, "registered_ops", ())
        with flag_gems.use_gems(include=list(enabled)) if enabled else nullcontext():
            row = evaluate(
                case,
                dtype,
                generated,
                args.seed,
                0 if args.check_only else args.replays,
                kernel_only=args.kernel_only,
            )
        row.update(
            op=op,
            arm=arm,
            phase=case.phase,
            config=args.config,
            dtype=dtype_key,
            seed=args.seed,
            device=dict(
                uuid=str(device.uuid),
                name=device.name,
                arch=[device.major, device.minor],
            ),
            software=dict(
                python=sys.version,
                flaggems_arch=os.environ.get("ARCH"),
                flaggems_ops=list(enabled),
                torch=str(torch.__version__),
                cuda=torch.version.cuda,
                matmul_precision=torch.get_float32_matmul_precision(),
                cudnn_tf32=torch.backends.cudnn.allow_tf32,
                deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                triton=version("triton"),
                triton_fp32_default=triton.knobs.language.fp32_default,
                vtc=version("vtc"),
                compiler=version("enzyme-ad"),
                ptxas=os.environ.get("TRITON_PTXAS_BLACKWELL_PATH")
                or os.environ.get("TRITON_PTXAS_PATH"),
            ),
            commit=git(checkout, "rev-parse", "HEAD"),
            dirty=bool(git(checkout, "status", "--porcelain")),
        )
        verify_dispatch(manifest()[op], row)
        return row


def worker():
    return ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn"))


def isolate_worker(op, config):
    # In a reused CUDA graph worker the large sort can alternate between
    # "Memset (Device)" and "Memset (Unknown)" for the same setup event.
    # Isolate both arms while keeping the complete trace checks strict.
    return op in HOPPER_CONFIGS or (
        op == "embedding_renorm_flags" and config == "dense"
    )


def run_case(pool, op, arm, args):
    try:
        return pool.submit(run, op, arm, args).result()
    except IncompleteTrace as exc:
        # After a long cold autotune, CUPTI can keep returning incomplete
        # traces in the same process. Repeat the entire case once in a fresh
        # worker, including validation. Never combine trials across workers.
        print(
            f"{op} {arm} restarting after incomplete CUDA captures: {exc}", flush=True
        )
        with worker() as retry:
            row = retry.submit(run, op, arm, args).result()
        row["discarded_worker"] = str(exc)
        return row


def compare(ref, vtc, *, verbose=True):
    for key in (
        "op",
        "phase",
        "config",
        "dtype",
        "seed",
        "inputs",
        "shapes",
        "active",
        "types",
        "device",
        "software",
    ):
        if ref[key] != vtc[key]:
            raise RuntimeError(f"Mismatched {key} across checkouts")
    if ref.get("cotangent_scale") != vtc.get("cotangent_scale"):
        raise RuntimeError("Mismatched cotangent_scale across checkouts")
    if ref.get("timing_mode") != vtc.get("timing_mode"):
        raise RuntimeError("Mismatched timing_mode across checkouts")
    if ref.get("kernel_only") != vtc.get("kernel_only"):
        raise RuntimeError("Mismatched kernel_only across checkouts")
    if ref.get("kernel_only"):
        expected = {ref["phase"] + "_kernels"}
        if any(set(row.get("runs_us", {})) != expected for row in (ref, vtc)):
            raise RuntimeError("Missing or mismatched kernel timing scope")
    ratios = {}
    if "runs_us" in ref:
        for scope, values in ref["runs_us"].items():
            if scope not in vtc["runs_us"]:
                continue
            a, b = median(values), median(vtc["runs_us"][scope])
            ratios[scope] = b / a
            if verbose:
                print(
                    f"{ref['op']} {scope}: FlagGems {a:.3f} us, VTC {b:.3f} us, VTC / FlagGems {b/a:.3f}x"
                )
    return ratios


def save(path, report):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true")
    parser.add_argument(
        "--op",
        choices=[*OPS, "all"],
        action="extend",
        nargs="+",
        metavar="NAME",
        help="One or more operators, or all. Repeatable. Use --list for names.",
    )
    parser.add_argument("--config", choices=("tail", "dense"), default="tail")
    parser.add_argument(
        "--dtype",
        choices=DTYPES,
        help="Use the default precision of each dispatch unless specified",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument(
        "--kernel-only",
        action="store_true",
        help="Time only the observed derivative or joint Triton launches, excluding setup",
    )
    parser.add_argument(
        "--replays", type=int, default=31, help="steady-state repetitions per trial"
    )
    parser.add_argument(
        "--output", type=Path, help="one JSON file with all selected results"
    )
    args = parser.parse_args()
    if args.list:
        print(
            *(OPS if not args.op or "all" in args.op else dict.fromkeys(args.op)),
            sep="\n",
        )
        return
    if args.replays < 5:
        parser.error("Use at least five replays")
    ops = args.op or ["swiglu"]
    ops = OPS if "all" in ops else list(dict.fromkeys(ops))
    selected, skipped = select_dtypes(ops, args.dtype, args.config)
    if skipped and "all" not in (args.op or []):
        parser.error(f"Unsupported dtype for {skipped}")
    for op, reason in skipped.items():
        print(f"{op:24} skipped ({reason})")
    ops = list(selected)
    mode = "check" if args.check_only else "kernels" if args.kernel_only else "timing"
    name = ops[0] if len(ops) == 1 else "selection"
    precision = (
        next(iter(selected.values())) if len(set(selected.values())) == 1 else "mixed"
    )
    path = (
        args.output
        or ROOT
        / "results"
        / "flaggems"
        / f"{name}-{args.config}-{precision}-{args.seed}-{mode}.json"
    )
    results = {op: {} for op in ops}
    report = dict(
        protocol=1,
        bench=git(ROOT, "rev-parse", "HEAD"),
        results=results,
        skipped=skipped,
    )
    failed = []
    for arm in ("ref", "vtc"):
        with worker() as pool:
            for op in ops:
                try:
                    if isolate_worker(op, args.config):
                        with worker() as isolated:
                            row = run_case(isolated, op, arm, args)
                    else:
                        row = run_case(pool, op, arm, args)
                    results[op][arm] = row
                    error = max(e["l2"] for e in row["errors"].values())
                    print(
                        f"{op:24} {arm:4} passed FP64, max relative L2 {error:.3g} ({row['dtype']})",
                        flush=True,
                    )
                    if arm == "vtc" and "error" not in results[op]["ref"]:
                        results[op]["vtc_over_ref"] = compare(results[op]["ref"], row)
                except Exception as exc:
                    traceback.print_exc()
                    results[op][arm] = {"error": f"{type(exc).__name__}: {exc}"}
                    failed.append(f"{op}/{arm}")
                save(path, report)
    print(f"Saved {path}")
    if failed:
        raise SystemExit("Failed checks: " + ", ".join(failed))


if __name__ == "__main__":
    main()
