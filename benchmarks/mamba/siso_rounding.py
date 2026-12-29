"""Diagnose angle gradients on sequence 0, head 0 of the upstream SISO tests.

Check the isolated and composed VJPs with the same BF16 limits.
After printing the sensitivity controls, exit unsuccessfully if the
composed calculation exceeds the limits on either checkout.
"""

import argparse
import math
import runpy
import sys
from contextlib import contextmanager
from importlib import import_module
from inspect import signature
from pathlib import Path
from unittest.mock import Mock, patch

import torch
from torch.nn import functional as F


def cpu(x):
    return x.detach().to("cpu", torch.float64)


def oracle(inputs, seeds, round_angles=False, supplied=None, packed=False):
    """FP64 causal attention, optionally adding just the public angle casts."""
    # This head's angular and step derivatives depend only on its own output
    # and its own terminal states. The shared Q/K factors are constants here.
    q, k, v, z, a = (cpu(inputs[key][0, :, 0]) for key in ("Q", "K", "V", "Z", "Angles"))
    q = q + cpu(inputs["Q_bias"][0])
    k = k + cpu(inputs["K_bias"][0])
    adt, dt, trap = (cpu(inputs[key][0, 0]) for key in ("ADT", "DT", "Trap"))
    angle0, s0, k0, v0 = (cpu(x[0, 0]) for x in inputs["Input_States"])
    for x in (a, dt, angle0):
        x.requires_grad_()

    # The upstream test hands the terminal states of the first half to
    # the second half. Only the angular state is narrowed in this control.
    def scan(x, step, initial):
        if round_angles:
            x = x.bfloat16().double()
        theta = (x.tanh() * (math.pi * step[:, None])).cumsum(0) + initial
        theta = theta.remainder(2 * math.pi)
        return theta.bfloat16().double() if round_angles else theta

    if supplied is None:
        if packed:
            theta = scan(a, dt, angle0)
        else:
            mid = len(q) // 2
            first = scan(a[:mid], dt[:mid], angle0)
            theta = torch.cat((first, scan(a[mid:], dt[mid:], first[-1])))
    else:
        # The actual angular boundary isolates SISO from the preceding scan.
        theta = supplied.requires_grad_()
    phi = F.pad(theta, (0, q.size(1) // 2 - theta.size(1)))
    c, s = phi.cos(), phi.sin()

    def rotate(x):
        x0, x1 = x[:, 0::2], x[:, 1::2]
        return torch.stack((x0 * c - x1 * s, x0 * s + x1 * c), dim=2).flatten(1)

    qr, kr = rotate(q), rotate(k)
    prefix = adt.cumsum(0)
    same = dt * trap.sigmoid()
    lag = dt - same
    initial = s0 + lag[0] * torch.outer(v0, k0)
    scaled = kr * (same + F.pad(lag[1:], (0, 1)))[:, None]
    decay = (prefix[:, None] - prefix[None, :]).clamp_max(0).exp().tril(-1)
    y = ((qr @ scaled.T) * decay) @ v + (qr @ initial.T) * prefix.exp()[:, None]
    y = y + v * (cpu(inputs["D"][0]) + (q * k).sum(-1) * same)[:, None]
    y = y * F.silu(z)
    state = initial * prefix[-1].exp() + v.T @ (scaled * (prefix[-1] - prefix).exp()[:, None])
    # The terminal V only depends on V. It cannot influence these three gradients.
    if supplied is not None:
        return torch.autograd.grad(
            (y, state, kr[-1]), theta, (cpu(seeds[0][0, :, 0]), cpu(seeds[2][0, 0]), cpu(seeds[3][0, 0]))
        )[0]
    return torch.autograd.grad(
        (y, theta[-1], state, kr[-1]),
        (a, dt, angle0),
        (cpu(seeds[0][0, :, 0]), *(cpu(u[0, 0]) for u in seeds[1:4])),
    )


@contextmanager
def observe_angles(mod):
    # Only observe public calls. Each wrapper returns its original result.
    forward = mod.angle_dt_fwd
    backward = mod.angle_dt_bwd
    angles, adjoints = [], []

    def record_theta(*args, **kwargs):
        out = forward(*args, **kwargs)
        angles.append(cpu(out[0][0, :, 0]))
        return out

    def record_gradient(grad_out, angle, dt, **kwargs):
        out = backward(grad_out, angle, dt, **kwargs)
        adjoints.append(
            (
                cpu(grad_out[0, :, 0]),
                cpu(out[0][0, :, 0]),
                cpu(out[1][0, 0]),
                cpu(out[2][0, 0]),
            )
        )
        return out

    with patch.object(mod, "angle_dt_fwd", record_theta), patch.object(mod, "angle_dt_bwd", record_gradient):
        yield angles, adjoints


def run(inputs, mod):
    def half(sl, state):
        values = {k: inputs[k][:, sl] for k in ("Q", "K", "V", "Angles", "Z")}
        values.update({k: inputs[k][:, :, sl] for k in ("ADT", "DT", "Trap")})
        values.update({k: inputs[k] for k in ("Q_bias", "K_bias", "D")})
        out = mod.mamba3_siso_combined(
            **values,
            Input_States=state,
            chunk_size=64,
            return_final_states=True,
        )
        return out, dict(values, Input_States=state)

    split = inputs["V"].size(1) // 2
    with observe_angles(mod) as (angles, adjoints):
        (first, *middle), data0 = half(slice(None, split), inputs["Input_States"])
        for x in middle:
            x.retain_grad()
        (last, *terminal), data1 = half(slice(split, None), tuple(middle))
        outputs = (torch.cat((first, last), dim=1), *terminal)
        # The upstream batched test draws an FP32 output cotangent. Autograd
        # casts it to the BF16 kernel output dtype before the pullback.
        seeds = (torch.randn_like(outputs[0], dtype=torch.float32), *(torch.randn_like(x) for x in terminal))
        torch.autograd.backward(outputs, seeds)

    measured = tuple(
        cpu(x)
        for x in (
            inputs["Angles"].grad[0, :, 0],
            inputs["DT"].grad[0, 0],
            inputs["Input_States"][0].grad[0, 0],
        )
    )
    seed0 = (seeds[0][:, :split].to(first.dtype), *(x.grad for x in middle))
    seed1 = (seeds[0][:, split:].to(last.dtype), *seeds[1:])
    halves = zip((data0, data1), (seed0, seed1), angles, reversed(adjoints), strict=True)
    return seeds, measured, halves


def run_packed(tests, mod):
    """Observe the actual upstream calls, preserving its RNG and FP32 output seed."""
    test = tests["test_mamba3_siso_combined_varlen"]
    kernel = mod.mamba3_siso_combined
    call = Mock(wraps=kernel)
    torch.cuda.set_per_process_memory_fraction(0.42)
    with (
        torch.autograd.graph.save_on_cpu(),
        observe_angles(mod) as (angles, adjoints),
        patch.object(torch.autograd, "backward", wraps=torch.autograd.backward) as backwards,
        patch.dict(test.__globals__, mamba3_siso_combined=call),
    ):
        test()
        call.assert_called_once()
        inputs = signature(kernel).bind(*call.call_args.args, **call.call_args.kwargs).arguments
        # The last backward call is on the kernel, following the reference.
        out, upstream = backwards.call_args.args
        length = int(inputs["cu_seqlens"][1])
        seeds = (upstream[0][:, :length], *upstream[1:])
        kernel_seeds = (seeds[0].to(out[0].dtype), *seeds[1:])

    # Check only sequence zero, head zero, just like the split-batch control.
    data = {k: inputs[k][:, :length] for k in ("Q", "K", "V", "Angles", "Z")}
    data.update({k: inputs[k][:, :, :length] for k in ("ADT", "DT", "Trap")})
    data.update({k: inputs[k] for k in ("Q_bias", "K_bias", "D", "Input_States")})
    measured = (
        cpu(inputs["Angles"].grad[0, :length, 0]),
        cpu(inputs["DT"].grad[0, 0, :length]),
        cpu(inputs["Input_States"][0].grad[0, 0]),
    )
    (observed,), ((dtheta, da, ddt, di),) = angles, adjoints
    isolated = (data, kernel_seeds, observed[:length], (dtheta[:length], da[:length], ddt[:length], di))
    return data, seeds, measured, [isolated]


def isolate(data, seeds, observed, adjoints):
    dtheta, da, ddt, di = adjoints
    expected_theta = oracle(data, seeds, supplied=observed)
    a = cpu(data["Angles"][0, :, 0].bfloat16()).requires_grad_()
    step = cpu(data["DT"][0, 0]).requires_grad_()
    init = cpu(data["Input_States"][0][0, 0]).requires_grad_()
    theta = ((a.tanh() * (math.pi * step[:, None])).cumsum(0) + init).remainder(2 * math.pi)
    expected_a, expected_dt, expected_initial = torch.autograd.grad(
        (theta, theta[-1]), (a, step, init), (dtheta, cpu(seeds[1][0, 0]))
    )
    for name, got, expected in (
        ("SISO dTheta", dtheta, expected_theta),
        ("angle-dt dAngles", da, expected_a),
        ("angle-dt dDT", ddt, expected_dt),
        ("angle-dt dInitial", di, expected_initial),
    ):
        err = (got - expected).abs()
        l2, peak = err.norm() / expected.norm(), err.max() / expected.abs().max()
        print(f"{name:16} relative L2 {l2:.6g} peak {peak:.6g}")
        if not (l2 <= 0.015 and peak <= 0.04):
            raise AssertionError(f"{name} fails the isolated FP64 check")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=["ref", "vtc"])
    parser.add_argument("--packed", action="store_true", help="run the original packed test with CPU offload")
    args = parser.parse_args()
    checkout = Path(__file__).resolve().parents[2] / ("mamba-" + args.arm)
    sys.path.insert(0, str(checkout))
    tests = runpy.run_path(str(checkout / "tests/ops/triton/test_mamba3_siso.py"))
    mod = import_module("mamba_ssm.ops.triton.mamba3.mamba3_siso_combined")
    if args.packed:
        inputs, seeds, actual, halves = run_packed(tests, mod)
    else:
        torch.manual_seed(42)
        inputs = tests["create_mamba3_siso_inputs"](
            16,
            2345,
            32,
            4,
            128,
            64,
            torch.bfloat16,
            "cuda",
            has_D=True,
            has_Z=True,
            has_input_states=True,
            requires_grad=True,
        )
        seeds, actual, halves = run(inputs, mod)
    for i, values in enumerate(halves):
        print("Packed" if args.packed else f"Half {i + 1}")
        isolate(*values)
    reference = oracle(inputs, seeds, packed=args.packed)
    rounded = oracle(inputs, seeds, round_angles=True, packed=args.packed)
    failures = []
    for name, got, exact, control in zip(
        ("dAngles", "dDT", "dInitialAngle"), actual, reference, rounded, strict=True
    ):
        for label, x, target in (
            ("kernel / FP64", got, exact),
            ("casts / FP64", control, exact),
            ("kernel / casts", got, control),
        ):
            err = (x - target).abs()
            l2, peak = err.norm() / target.norm(), err.max() / target.abs().max()
            q95 = tests["relative_error"](x, target, print_top_errors=False)
            print(f"{name:16} {label:16} relative L2 {l2:.6g} peak {peak:.6g} masked p95 {q95:.6g}")
            if label == "kernel / FP64" and not (l2 <= 0.015 and peak <= 0.04):
                failures.append(name)
    if failures:
        raise SystemExit("Composed SISO failed BF16 limits vs FP64 for " + ", ".join(failures))


if __name__ == "__main__":
    main()
