"""Check double input storage separately from the paired timing dtypes."""

import argparse
import os
import sys
from pathlib import Path

if __package__:
    from .benchmark import ROOT, evaluate
    from .cases import CONFIGS, OPERATORS, make_case
else:
    from benchmark import ROOT, evaluate
    from cases import CONFIGS, OPERATORS, make_case


# These primals constrain their matrix operands, activations or state.
# Use double parameters alongside the normal activations by default.
MIXED = {
    "bmm": ("a",),
    "chunk-state": ("B", "dt", "dA_cumsum"),
    "chunk-scan": ("D", "dt", "dA_cumsum"),
    "siso": ("Q_bias", "K_bias", "D"),
}


def check_recomputed_norm():
    """Separate agreement between FP32 computations from FP64 output storage."""
    import torch
    from mamba_ssm.ops.triton.layernorm_gated import _layer_norm_bwd, _layer_norm_fwd
    from torch.nn import functional as F

    def launch(args, opts, recompute):
        if recompute:
            dz, out = args[1].new_full((2, 13, 197), 9).unbind()
            dest = {"recompute_output": True, "dz": dz[:, :192], "out": out[:, :192]}
        else:
            dest = {}
        return _layer_norm_bwd(*args, **opts, **dest)

    modes = [(False, True, True), (True, False, True), (False, False, True), (False, False, False)]
    failures, worst = 0, 0
    for private in (False, True):
        os.environ["MAMBA_DETERMINISTIC"] = str(int(private))
        for rms, before, bias in modes:
            torch.manual_seed(24)
            x, z = torch.randn(2, 13, 194, device="cuda").double().unbind()
            x, z = x[:, :192], z[:, :192]
            w, b = torch.randn(2, 192, device="cuda").double().unbind()
            if not bias:
                b = None
            kw = {"group_size": 64, "norm_before_gate": before, "is_rms_norm": rms}
            y, mean, rstd = _layer_norm_fwd(x, w, b, 1e-5, z, **kw)
            g = torch.randn_like(y)

            leaves = [v.cpu().requires_grad_() if v is not None else None for v in (x, w, b, z)]
            a, weight, offset, gate = leaves
            u = (a if before else a * F.silu(gate)).reshape(13, 3, 64)
            normalize = F.rms_norm if rms else F.layer_norm
            ref = normalize(u, (64,), eps=1e-5).reshape_as(a) * weight
            if bias:
                ref = ref + offset
            if before:
                ref = ref * F.silu(gate)
            expected = torch.autograd.grad(ref, [v for v in leaves if v is not None], g.cpu())

            args = (g, x, w, b, 1e-5, mean, rstd, z)
            plain, replay = launch(args, kw, False), launch(args, kw, True)
            value = replay[-1]
            for actual in (value, y):
                torch.testing.assert_close(actual.cpu(), ref, atol=3e-6, rtol=3e-6)
            for run, grads in ((False, plain), (True, replay)):
                for got, want in zip((v for v in grads[:4] if v is not None), expected, strict=True):
                    torch.testing.assert_close(got.cpu(), want, atol=5e-6, rtol=5e-6)
                if private:
                    for _ in range(3):
                        again = launch(args, kw, run)
                        assert all(
                            a is b if a is None else torch.equal(a, b)
                            for a, b in zip(grads, again, strict=True)
                        )
            equal = [torch.equal(a, b) for a, b in zip(plain, replay[:-1], strict=True) if a is not None]
            delta = (value - y).abs().max().item()
            worst = max(worst, delta)
            print("Private", private, kw, "max absolute difference", delta, "bitwise VJPs", equal)
            try:
                torch.testing.assert_close(value, y)
            except AssertionError:
                failures += 1
    print("All eight FP64 math checks passed. Largest absolute replay difference", worst)
    if failures:
        raise AssertionError(f"{failures} replays exceed the default FP64 storage tolerance")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("ref", "vtc"))
    parser.add_argument("op", choices=OPERATORS)
    parser.add_argument("--wide", action="store_true", help="also widen the remaining FP32 inputs")
    parser.add_argument("--recompute", action="store_true", help="stress double gated norm replay")
    args = parser.parse_args()
    if args.recompute and (args.op != "gated-norm" or args.wide):
        parser.error("--recompute requires gated-norm without --wide")
    checkout = ROOT / ("mamba-" + args.arm)
    sys.path[:0] = [str(checkout), str(ROOT / "benchmarks")]
    os.environ["TRITON_F32_DEFAULT"] = "ieee"
    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"

    import mamba_ssm
    import torch

    if Path(mamba_ssm.__file__).resolve().parents[1] != checkout:
        raise RuntimeError(f"Wrong Mamba checkout: {mamba_ssm.__file__}")
    if args.recompute:
        return check_recomputed_norm()
    op = args.op
    config = {"bmm": "both", "layer-norm": "parallel"}.get(op, CONFIGS[op][0])
    generated = args.arm == "vtc"
    # The primal still computes in FP32 or uses BF16 activations. Keep
    # exactly the paired suite's thresholds against its CPU FP64 equations.
    dtype = torch.bfloat16 if op == "siso" else torch.float32
    flags = {"primal": OPERATORS[op][0], "seed": 42, "replay": "eager", "phase": "backward"}
    torch.manual_seed(flags["seed"])
    with torch.cuda.stream(torch.cuda.Stream()):
        case = make_case(op, config, dtype, generated)
        selected = (
            [k for k, v in case.inputs.items() if v.dtype == torch.float32]
            if args.wide or op not in MIXED
            else MIXED[op]
        )
        for name in selected:
            case.inputs[name] = case.inputs[name].double()
        print(f"{op}/{config} {args.arm} with double {', '.join(selected)}", flush=True)
        row = evaluate(case, flags, dtype, generated, check_only=True)
    if op == "chunk-scan":
        for name in row["active_inputs"]:
            assert row["outputs"]["d" + name][1] == str(case.inputs[name].dtype)
    print("Inputs and seeds", row["inputs"])
    for name, error in row["errors"].items():
        print(name, row["outputs"][name][1], "relative L2", error["l2"])
    print("Passed", op, args.arm)


if __name__ == "__main__":
    main()
