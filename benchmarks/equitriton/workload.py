"""Packed and split-coordinate launches, with an independent CPU oracle."""

import hashlib
from importlib import import_module

import torch
import triton
from e3nn.o3._spherical_harmonics import _spherical_harmonics

# Relative L2 and peak error per tensor. Even the FP64 kernels contain
# coefficients rounded to FP32 by Triton. No tolerance depends on the arm.
LIMITS = {
    torch.float64: (1e-6, 4e-6),
    torch.float32: (3e-6, 1e-5),
    torch.float16: (0.003, 0.008),
    torch.bfloat16: (0.015, 0.04),
}


def fingerprint(values):
    digest = hashlib.sha256()
    for value in values:
        digest.update(str((value.shape, value.dtype, value.stride())).encode())
        # A unit dimension can be contiguous with a stride greater than
        # one, but view(uint8) requires a unit final stride.
        host = value.detach().to("cpu", copy=True, memory_format=torch.contiguous_format)
        digest.update(host.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def error(actual, expected):
    if actual.shape != expected.shape or expected.dtype != torch.float64:
        raise ValueError("Expected matching shapes and an FP64 reference")
    diff = actual.detach().cpu().double() - expected
    if not torch.isfinite(diff).all():
        raise AssertionError("Nonfinite result or unwritten output")
    return {
        "l2": float(diff.norm() / expected.norm().clamp_min(1e-30)),
        "linf": float(diff.abs().max() / expected.abs().max().clamp_min(1e-30)),
        "max_abs": float(diff.abs().max()),
    }


def check(actual, expected):
    errors = error(actual, expected)
    l2, peak = LIMITS[actual.dtype]
    errors["passed"] = errors["l2"] <= l2 and errors["linf"] <= peak
    return errors


def oracle(case, coords, cotangent):
    x = coords.detach().double().requires_grad_()
    y = _spherical_harmonics(case.order, *x.unbind(-1))
    if case.family == "direct":
        y = y[:, case.order**2 :]
    elif case.family == "cumulative":
        y = y[:, 1:]  # The constant comes from the caller, outside Triton.
    # Give the constant-only control a differentiable zero dependency.
    (dx,) = torch.autograd.grad(y + x[:, :1] * 0, x, cotangent.double())
    return y.detach(), dx


class Workload:
    def __init__(self, case, generated, rows, dtype, seed):
        self.case, self.generated = case, generated
        rng = torch.Generator().manual_seed(seed)
        xyz = (torch.rand(rows, 3, generator=rng, dtype=torch.float64) * 2 - 1).to(dtype)
        if rows >= 3:
            xyz[0] = torch.tensor([0, -1, 0])
            xyz[1].zero_()
        dy = torch.randn(rows, case.width, generator=rng, dtype=torch.float64).to(dtype)
        self.xyz = xyz
        self.expected, self.dx = oracle(case, xyz, dy)
        module = import_module(f"equitriton.sph_harm.{case.module}")
        self.special = case.name == "cumulative-1"
        self.split = case.family == "cumulative"
        self.flags = {"zeroed": True} if generated else {}
        self.diagnostics = {}
        self.launch_options = {}
        self.fwd = getattr(module, case.stem + "_fwd")
        if not self.special:
            self.bwd = getattr(module, case.stem + "_bwd")
        if self.split:
            self.inputs = tuple(x.cuda(memory_format=torch.contiguous_format) for x in xyz.unbind(1))
            self.grid = (triton.next_power_of_2(triton.cdiv(rows, case.block)),)
            self.outputs = tuple(torch.full_like(self.inputs[0], float("nan")) for _ in range(case.width))
            self.seeds = tuple(g.cuda(memory_format=torch.contiguous_format) for g in dy.unbind(1))
            self.args = (case.block, rows)
        else:
            self.inputs = (xyz.cuda(),)
            # Preserve the archived packed grid for both arms, even when
            # a newer binding fixes its excess programs.
            self.grid = (rows,)
            self.outputs = (torch.full_like(dy, float("nan"), device="cuda"),)
            self.seeds = (dy.cuda(),)
            self.args = (case.block, xyz.numel(), dy.numel())
            if case.family == "direct":
                self.args += (0, case.width)
        self.grads = tuple(torch.zeros_like(x) for x in self.inputs)
        if self.special:
            # The upstream first-order binding uses three PyTorch multiplies.
            # Compare the entire backward on both sides as a separate control.
            from equitriton.sph_harm.bindings import FirstOrderSphericalHarmonics

            self.inputs = tuple(x.requires_grad_() for x in self.inputs)
            self.seeds = (torch.cat((torch.ones_like(dy[:, :1]), dy), 1).cuda(),)
        self.fingerprint = fingerprint(self.inputs + self.seeds)
        if self.special:
            self.bound = FirstOrderSphericalHarmonics.apply(*self.inputs)
            self.bwd = FirstOrderSphericalHarmonics.backward
        self.fwd[self.grid](*self.inputs, *self.outputs, *self.args)
        self.forward = torch.stack(self.outputs, 1) if self.split else self.outputs[0]
        if self.special:
            if not torch.equal(self.bound[:, 1:], self.forward) or not (self.bound[:, 0] == 1).all():
                raise AssertionError("Cumulative first-order binding differs from the kernel")
        self.forward_digest = fingerprint(self.outputs)
        if case.name == "direct-8" and not generated:
            # Only the frozen *forward* has this defect. Verify its exact
            # discrepancy and keep its e3nn error visible in the report.
            self.diagnostics["frozen_y_vs_e3nn"] = error(self.forward, self.expected)
            y = xyz[:, 1].double()
            self.expected[:, 8] += 17**0.5 * (y**7 - y**8)
        self.check_inputs()

    def set_launch(self, block, warps, stages):
        """Change only the raw reverse geometry, leaving the forward fixed."""
        self.grid = (triton.cdiv(len(self.xyz), block),)
        self.args = (block, *self.args[1:])
        self.launch_options = {"num_warps": warps, "num_stages": stages}

    def check_inputs(self):
        if fingerprint(self.inputs + self.seeds) != self.fingerprint:
            raise AssertionError("Modified coordinates or incoming cotangent")
        if fingerprint(self.outputs) != self.forward_digest:
            raise AssertionError("Backward modified the forward output")

    def backward(self, *, prefilled=False, raw=False):
        if self.special:
            # Call the actual backward on its saved context on both sides.
            # Upstream squeeze() produces scalars for N=1. Restore the
            # singleton dimension as a view before comparing components.
            with torch.no_grad():
                grads = self.bwd(self.bound.grad_fn, self.seeds[0])
            self.grads = tuple(g.view_as(x) for g, x in zip(grads[:3], self.inputs, strict=True))
            return
        if not prefilled:
            for buf in self.grads:
                buf.zero_()
        seeds = self.seeds
        if self.split and not self.generated and not raw:
            # Reference kernels consume Y_23 before Y_22. Route the
            # same cotangent to the correct argument without device work.
            seeds = (*seeds[:5], seeds[6], seeds[5], *seeds[7:])
        flags = {} if prefilled else self.flags
        return self.bwd[self.grid](
            *self.inputs, *self.grads, *seeds, *self.args, **flags, **self.launch_options
        )

    def gradient(self):
        return torch.stack(self.grads, 1) if self.split else self.grads[0]

    def check_gradient(self):
        grad = self.gradient()
        return {f"d{axis}": check(grad[:, i], self.dx[:, i]) for i, axis in enumerate("xyz")}

    def check_columns(self):
        """Compare individual rows of the local Jacobian with FP64 autograd."""
        errors = {}
        saved = self.seeds
        for col in range(self.case.width):
            basis = self.xyz.new_zeros((len(self.xyz), self.case.width))
            basis[:, col] = 1
            _, expected = oracle(self.case, self.xyz, basis)
            if self.special:
                # Column 0 of the public result is the caller's constant.
                self.seeds = (torch.cat((torch.zeros_like(basis[:, :1]), basis), 1).cuda(),)
            elif self.split:
                self.seeds = tuple(s.cuda(memory_format=torch.contiguous_format) for s in basis.unbind(1))
            else:
                self.seeds = (basis.cuda(),)
            before = fingerprint(self.seeds)
            self.backward()
            errors[f"column_{col}"] = check(self.gradient(), expected)
            if fingerprint(self.seeds) != before:
                raise AssertionError(f"Modified basis seed {col}")
        self.seeds = saved
        self.check_inputs()
        return errors

    def validate(self, check_columns=False):
        label = "frozen_y_with_known_defect" if self.diagnostics else "y"
        errors = {label: check(self.forward, self.expected)}
        if self.split and not self.special and not self.generated:
            self.backward(raw=True)
            self.diagnostics["unpermuted_dx_vs_e3nn"] = error(self.gradient(), self.dx)
            self.check_inputs()
        self.backward()
        errors.update(self.check_gradient())
        self.check_inputs()
        if not self.special:
            additive = self.case.family == "direct"
            for buf in self.grads:
                buf.fill_(0.25 if additive else float("nan"))
            self.backward(prefilled=True)
            if additive:
                errors["accumulation"] = check(self.gradient(), self.dx + 0.25)
            else:
                errors["overwrite"] = check(self.gradient(), self.dx)
            self.check_inputs()
        originals = tuple(s.clone() for s in self.seeds)
        for seed in self.seeds:
            seed.zero_()
        self.backward()
        if torch.count_nonzero(self.gradient()) or any(torch.count_nonzero(s) for s in self.seeds):
            raise AssertionError("Stale gradient or mutation on second call with zero cotangent")
        for seed, saved in zip(self.seeds, originals):
            seed.copy_(saved)
        self.check_inputs()
        if check_columns:
            errors.update(self.check_columns())
        return errors
