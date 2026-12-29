"""Run numerical diagnostics for profiles outside the paired timing set."""

import argparse
from pathlib import Path
import subprocess
import sys


def diagnose(arm, op, config, kind):
    import torch
    from cases import make_case
    from measurement import observe, tensors, check

    torch.manual_seed(42)
    dtype = {
        "fp64": torch.float64,
        "fp32": torch.float32,
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
    }[kind]
    case = make_case(op, config, dtype, arm == "vtc")
    gpu = tuple(x.cuda() for x in case.inputs.values())
    cpu = tuple(
        x.double().requires_grad_(k in case.active) if x.is_floating_point() else x
        for k, x in case.inputs.items()
    )
    actual = tensors(case.forward(*gpu))
    ref = tensors(case.reference(*cpu))
    rng = torch.Generator().manual_seed(43)
    upstream = tuple(
        torch.randn(actual[i].shape, generator=rng)
        .mul(case.cotangent_scale)
        .to(actual[i].dtype)
        for i in case.differentiable
    )
    seeds = tuple(x.cuda() for x in upstream)
    expected = torch.autograd.grad(
        tuple(ref[i] for i in case.differentiable),
        [cpu[tuple(case.inputs).index(k)] for k in case.active],
        tuple(x.double() for x in upstream),
    )
    results, launches = observe(lambda: case.backward(gpu, actual, seeds))
    # A first call can include hundreds of autotuning trials.
    from collections import Counter

    print(
        arm, op, config, kind, dict(Counter(k["kernel"] for k in launches)), flush=True
    )
    names = [f"out{i}" for i in range(len(actual))] + ["d" + k for k in case.active]
    for key, a, b in zip(names, actual + results, ref + expected, strict=True):
        err = a.detach().cpu().double() - b
        i = err.abs().reshape(-1).argmax()
        try:
            stats = check({key: a}, {key: b}, dtype)
            print(stats, flush=True)
        except AssertionError as e:
            print(
                e,
                "at",
                i.item(),
                a.reshape(-1)[i].item(),
                "vs",
                b.reshape(-1)[i].item(),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", choices=("ref", "vtc"))
    p.add_argument("--op", default="sinc")
    p.add_argument("--dtype", choices=("fp16", "bf16", "fp32", "fp64"))
    args = p.parse_args()
    if args.arm is None:
        for arm in ("ref", "vtc"):
            subprocess.run(
                [
                    sys.executable,
                    __file__,
                    "--arm",
                    arm,
                    "--op",
                    args.op,
                    *(["--dtype", args.dtype] if args.dtype else []),
                ],
                check=True,
            )
    else:
        from benchmark import ROOT
        import os

        src = ROOT / f"flaggems-{args.arm}" / "src"
        sys.path.insert(0, str(src))
        cache = Path(os.environ.get("FLAGGEMS_CACHE_DIR", Path.home() / ".flaggems"))
        os.environ["FLAGGEMS_CACHE_DIR"] = str(cache / "vtc-bench" / args.arm)
        import torch
        import flag_gems

        assert Path(flag_gems.__file__).resolve().parents[1] == src
        torch.set_num_threads(min(6, torch.get_num_threads()))
        for config in ("tail", "dense"):
            for kind in ((args.dtype,) if args.dtype else ("fp16", "bf16")):
                diagnose(args.arm, args.op, config, kind)
