"""Locate ReLU sign changes in NeMo's TF32 subsampling case on SM120."""

import argparse
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark import ROOT, make_case, select_checkout
from measurement import check


def truncate(x):
    # Model a tensor-core dot that sees the high 10 fraction bits.
    # Inputs in this probe are finite FP32, with no subnormals.
    return (x.contiguous().view(torch.int32) & -8192).view(torch.float32)


def preactivation(tensors):
    x = tensors["mel"].double()
    lengths = tensors["lengths"][:, None, None, None]
    x = x * (torch.arange(x.size(2))[None, None, :, None] < lengths)
    z = F.conv2d(x, tensors["conv_weight"].double(), tensors["conv_bias"].double(), stride=2, padding=1)
    valid = torch.arange(z.size(2))[None, None, :, None] < (lengths + 1) // 2
    return z * valid


def probe(arm, seed):
    select_checkout(ROOT / f"nemo-{arm}")
    torch.manual_seed(seed)
    case = make_case("subsampling", "tf32")
    inputs = case.tensors
    truncated = {**inputs, **{k: truncate(inputs[k]) for k in ("mel", "conv_weight")}}
    full, low = map(preactivation, (inputs, truncated))
    changed = (full > 0) != (low > 0)
    print(f"seed {seed}, {changed.sum().item()} valid ReLU sign changes")
    for index in changed.nonzero().tolist():
        print(index, full[tuple(index)].item(), "->", low[tuple(index)].item())

    def evaluate(tensors, gpu=False):
        def convert(x):
            if gpu:
                return x.cuda()
            return x.double() if x.is_floating_point() else x

        args = {k: convert(x).requires_grad_(k in case.active) for k, x in tensors.items()}
        y = (case.forward if gpu else case.reference)(**args)
        dy = torch.randn(y.shape, generator=torch.Generator().manual_seed(seed + 1))
        grad = torch.autograd.grad(y, [args[k] for k in case.active], dy.to(y))
        return {"out": y.detach(), **dict(zip(("d_" + k for k in case.active), grad, strict=True))}

    with case.settings(), torch.cuda.stream(torch.cuda.Stream()):
        actual = evaluate(inputs, gpu=True)
        exact = evaluate(inputs)
        for name in actual:
            try:
                check({name: actual[name]}, {name: exact[name]}, "tf32")
            except AssertionError as error:
                print("Full-input discrepancy", error)
        # Differentiate the original mathematical function at the effective
        # dot inputs. This independent diagnostic never replaces the suite's
        # full-input FP64 check. Keep the same numerical limits for both.
        nearby = evaluate(truncated)
        errors = check(actual, nearby, "tf32")
    for name, error in errors.items():
        print(f"{arm} truncated-input {name} L2={error['l2']:.6g} Linf={error['linf']:.6g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("ref", "vtc"))
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()
    probe(args.arm, args.seed)
