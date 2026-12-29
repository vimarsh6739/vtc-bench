"""Reproduce the STU suite's precision-state dependence with the same model and inputs."""

import argparse
from pathlib import Path
import random
import sys

import torch


def check(allow_tf32):
    from generative_recommenders.modules.tests.stu_test import StuTest

    # Test the first generated example of test_triton at Hypothesis seed 42.
    random.seed(42)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    case = StuTest()
    try:
        case.test_triton.hypothesis.inner_test(
            case,
            causal=True,
            num_layers=2,
            num_heads=1,
            max_uih_len=20,
            batch_size=8,
            embedding_dim=16,
            attention_dim=32,
            linear_hidden_dim=64,
            has_multiple_targets=True,
            contextual_seq_len=0,
            use_group_norm=True,
            recompute_uvqk_in_backward=True,
            recompute_normed_x_in_backward=True,
            recompute_y_in_backward=True,
            empty_inputs=False,
            dtype=torch.float32,
        )
    except AssertionError as error:
        print("FAIL", args.arm, "TF32", allow_tf32, error, flush=True)
        return False
    print("PASS", args.arm, "TF32", allow_tf32, flush=True)
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("ref", "vtc"))
    args = parser.parse_args()
    path = Path(__file__).resolve()
    root = path.parents[3]
    checkout = root / f"generative-recommenders-{args.arm}"
    sys.path[:0] = [str(path.parents[1]), str(checkout)]
    import fbgemm_gpu  # noqa: F401

    if args.arm == "ref":
        from compat import ReferencePorts

        ports = ReferencePorts(
            checkout,
            root / "results/generative-recommenders/reference-ports",
            {"triton_layer_norm", "triton_hstu_linear", "triton_hstu_attention"},
        )
        sys.meta_path.insert(0, ports)

    if not all([check(False), check(True)]):
        raise SystemExit(1)
