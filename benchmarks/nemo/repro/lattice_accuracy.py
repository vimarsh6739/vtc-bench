"""Compare the same lattice in FP32 and FP64 and check its path probabilities."""

import argparse
import sys
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=["ref", "vtc"])
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from benchmark import ROOT, make_case, select_checkout
    from measurement import check

    select_checkout(ROOT / f"nemo-{args.arm}")
    torch.manual_seed(42)
    case = make_case("rnnt-loss", "large-fp32")
    seed = torch.randn(3, generator=torch.Generator().manual_seed(43))

    def evaluate(function, device, dtype):
        inputs = {
            name: x.to(device, dtype if x.is_floating_point() else x.dtype).requires_grad_(
                name in case.active
            )
            for name, x in case.tensors.items()
        }
        loss = function(**inputs)
        target, blank = torch.autograd.grad(loss, [inputs[k] for k in case.active], seed.to(loss))
        # Every path emits each label once and consumes one blank per
        # frame. The first sample uses all frames and all label positions.
        dt, db = target[0].double(), blank[0].double()
        print(
            device,
            dtype,
            "max target mass error",
            float((dt.sum(0)[:-1] + seed[0].item()).abs().max()),
            "max blank mass error",
            float((db.sum(1) + seed[0].item()).abs().max()),
        )
        return {"loss": loss.detach().cpu(), "d_target": target.cpu(), "d_blank": blank.cpu()}

    oracle = evaluate(case.reference, "cpu", torch.float64)
    for function, device, precision in (
        (case.reference, "cpu", "fp32"),
        (case.forward, "cuda", "fp64"),
        (case.forward, "cuda", "fp32"),
    ):
        values = evaluate(function, device, torch.float64 if precision == "fp64" else torch.float32)
        print(check(values, oracle, precision))


if __name__ == "__main__":
    main()
