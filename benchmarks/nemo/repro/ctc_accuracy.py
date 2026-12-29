"""Recheck the upstream production-size gradient against CPU FP64 in either checkout."""

import argparse
import sys
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=["ref", "vtc"])
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from benchmark import ROOT, select_checkout

    select_checkout(ROOT / f"nemo-{args.arm}")
    from nemo.collections.asr.parts.triton.ctc_loss import packed_ctc_loss

    # Follow NeMo's test_production_shape RNG sequence, including the device.
    torch.manual_seed(13)
    lengths = torch.tensor([667, 401, 123, 50, 599, 300], device="cuda")
    nlabels = lengths // 6
    targets = torch.randint(0, 1026, (6, int(nlabels.max())), device="cuda")
    logits = torch.randn(6, 667, 1027, device="cuda")
    mask = torch.arange(667, device="cuda")[None, :] < lengths[:, None]
    cu = torch.nn.functional.pad(lengths.cumsum(0), (1, 0))

    def padded(x):
        x.requires_grad_()
        loss = torch.nn.functional.ctc_loss(
            x.log_softmax(-1).transpose(0, 1),
            targets.to(x.device),
            lengths.to(x.device),
            nlabels.to(x.device),
            blank=1026,
            reduction="none",
        )
        (grad,) = torch.autograd.grad(loss.mean(), x)
        return grad.cuda()[mask]

    fp64 = padded(logits.cpu().double())
    fp32 = padded(logits.clone())
    x = logits.requires_grad_()
    loss = packed_ctc_loss(x.log_softmax(-1)[mask], cu, lengths, targets, nlabels, blank=1026)
    (grad,) = torch.autograd.grad(loss.mean(), x)
    for name, g in (("cuda-fp32", fp32), (args.arm, grad[mask])):
        diff = (g - fp64).abs()
        print(
            name,
            "max abs",
            float(diff.max()),
            "relative L2",
            float(diff.norm() / fp64.norm()),
            "outside test tolerance",
            int((diff > 1e-4 * (1 + fp64.abs())).sum()),
        )
    torch.testing.assert_close(grad[mask].double(), fp64, rtol=1e-4, atol=1e-4)


if __name__ == "__main__":
    main()
