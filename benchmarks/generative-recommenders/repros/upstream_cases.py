"""Run fixed variants through upstream test bodies with their original assertions."""

import argparse
import itertools
from pathlib import Path
import random
import sys

import torch


def projection():
    from generative_recommenders.ops.tests.hstu_compute_test import HSTUComputeTest

    case = HSTUComputeTest()
    flags = (False, True)
    failures = 0
    for group, dtype, cu, cx, activation, replay in itertools.product(
        flags, (torch.float32, torch.bfloat16), flags, flags, ("none", "sigmoid", "silu"), flags
    ):
        label = f"group={group} {dtype} concat_u={cu} concat_x={cx} {activation} recompute={replay}"
        try:
            case._test_compute_output(
                N=1000,
                D=128,
                L=512,
                concat_u=cu,
                concat_x=cx,
                mul_u_activation_type=activation,
                group_norm=group,
                num_heads=4,
                training=False,
                recompute_y_in_backward=replay,
                dtype=dtype,
                test_backward=True,
                ref_kernel=HammerKernel.PYTORCH,
                opt_kernel=HammerKernel.TRITON,
            )
        except AssertionError as exc:
            print("FAIL", label, exc, flush=True)
            failures += 1
        else:
            print("PASS", label, flush=True)
    if failures:
        raise SystemExit(f"{failures} failing upstream projection assertions")


def attention():
    # These tests use FBGEMM operators in the reference.
    import fbgemm_gpu  # noqa: F401
    from generative_recommenders.ops.tests.hstu_attention_test import (
        HSTUAttentionTest,
        test_attn,
        test_delta_attn,
    )
    from generative_recommenders.ops.tests.hstu_attention_tma_test import HSTUAttentionTmaTest

    for tma, dtype in itertools.product((False, True), (torch.float32, torch.bfloat16)):
        random.seed(42)
        torch.manual_seed(42)
        params = dict(
            batch_size=4,
            heads=2,
            max_uih_len=100,
            max_targets=20,
            attn_dim=32,
            hidden_dim=16,
            has_multiple_targets=True,
            has_max_attn_len=True,
            contextual_seq_len=10,
            dtype=dtype,
        )
        kernels = dict(ref_kernel=HammerKernel.PYTORCH, real_kernel=HammerKernel.TRITON, enable_tma=tma)
        test_attn(**params, **kernels, causal=True, test_backward=True)
        print("PASS attention", dtype, "TMA", tma, flush=True)
        test_delta_attn(**params, **kernels, delta_size=20)
        print("PASS delta", dtype, "TMA", tma, flush=True)
        # Supply the same dimensions to the upstream cache test without
        # sampling a second random set of 200 shapes.
        if tma:
            cache, instance = HSTUAttentionTmaTest.test_cache_tma, HSTUAttentionTmaTest()
        else:
            cache, instance = HSTUAttentionTest.test_cache, HSTUAttentionTest()
        cache.hypothesis.inner_test(instance, **params, delta_size=20)
        print("PASS cache", dtype, "TMA", tma, flush=True)


def preprocess_tma():
    """Check the real packed UVQK caller on a TMA-capable GPU outside its default dispatch."""
    from unittest.mock import patch

    import fbgemm_gpu  # noqa: F401
    from generative_recommenders.ops.tests.hstu_compute_test import HSTUComputeTest
    from generative_recommenders.ops.triton import triton_hstu_preprocess_and_attention as preprocess

    for replay, norm in itertools.product((False, True), repeat=2):
        random.seed(42)
        torch.manual_seed(42)
        with patch.object(preprocess, "_should_enable_tma", return_value=True) as tma:
            HSTUComputeTest()._test_hstu_preprocess_and_attention(
                batch_size=4,
                heads=2,
                max_uih_len=100,
                max_targets=20,
                embedding_dim=32,
                attn_dim=32,
                hidden_dim=16,
                causal=True,
                has_multiple_targets=True,
                has_max_attn_len=True,
                dtype=torch.float32,
                ref_kernel=HammerKernel.PYTORCH,
                real_kernel=HammerKernel.TRITON,
                test_backward=True,
                contextual_seq_len=0,
                sort_by_length=True,
                recompute_uvqk_in_backward=replay,
                recompute_normed_x_in_backward=norm,
            )
            tma.assert_called_once_with()
        print(f"PASS packed TMA recompute_uvqk={replay} recompute_normed_x={norm}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=("projection", "attention", "preprocess-tma"))
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "generative-recommenders-vtc"))
    from generative_recommenders.common import HammerKernel

    if args.suite == "projection":
        projection()
    elif args.suite == "attention":
        attention()
    else:
        preprocess_tma()
