"""Reproduce reference bugs and high-order rounding independently of timing."""

import argparse
import os
import sys
from ctypes import c_float
from importlib import import_module

import torch
from cases import CASES, ROOT
from e3nn.o3._spherical_harmonics import _spherical_harmonics
from workload import Workload, error, oracle


def reference():
    """One-hot probes against the frozen kernel definitions."""
    import vtc

    from equitriton.sph_harm.direct.utils import torch_spherical_harmonic

    for order in (2, 3, 4):
        case = CASES[f"cumulative-{order}"]
        work = Workload(case, False, 131, torch.float64, 42)
        xyz = torch.stack(work.inputs, 1).cpu()
        for index in (5, 6):
            for i, seed in enumerate(work.seeds):
                seed.fill_(float(i == index))
            _, dx = oracle(case, xyz, torch.stack(work.seeds, 1).cpu())
            work.backward(raw=True)
            native = error(work.gradient(), dx)["l2"]
            work.backward()
            routed = error(work.gradient(), dx)["l2"]
            print(case.name, f"Y2{index - 3} raw={native:.4g} routed={routed:.4g}")
            assert native > 0.1 and routed < 1e-6

    # In addition to the corrected benchmark pair, differentiate the
    # *unmodified* y**7 primal. Its derivative must differ from the
    # archived VJP, which instead follows the intended degree-eight law.
    case = CASES["direct-8"]
    work = Workload(case, False, 131, torch.float64, 42)
    x = work.inputs[0].cpu().requires_grad_()
    dy = work.seeds[0]
    dy.zero_()
    dy[:, 8] = 1
    original = torch_spherical_harmonic(8, x)
    (original_dx,) = torch.autograd.grad(original, x, dy.cpu())
    expected, dx = oracle(case, x, dy.cpu())
    work.backward()
    hand = work.gradient().clone()
    grad = torch.zeros_like(work.inputs[0])
    reverse = vtc.autodiff(work.fwd, fast_math=True, zeroed_grad_args=("coord_ptr",))
    saved = dy.clone()
    reverse[work.grid](
        vtc.Duplicated(work.inputs[0], grad),
        vtc.DuplicatedNoNeed.from_seed(dy),
        *work.args,
    )
    assert torch.equal(dy, saved)
    assert error(work.forward, original.detach())["l2"] < 1e-6
    assert error(grad, original_dx)["l2"] < 1e-6
    assert error(hand, dx)["l2"] < 1e-6
    assert error(hand, original_dx)["l2"] > 0.01
    print("direct-8 Y08 at (0, -1, 0), frozen / e3nn", work.forward[0, 8].item(), expected[0, 8].item())
    print("VTC vs frozen polynomial", error(grad, original_dx))
    print("handwritten vs frozen polynomial", error(hand, original_dx))
    print("handwritten vs e3nn", error(hand, dx))


def quantized(function):
    """Change only scalar literal precision in the PyTorch mirror, never the kernels."""
    graph = torch.fx.symbolic_trace(function)
    for node in graph.graph.nodes:
        node.args = tuple(c_float(a).value if isinstance(a, float) else a for a in node.args)
    graph.recompile()
    return graph


def narrow():
    """Keep identical quantized coordinates and cotangents in all three probes."""
    for order, dtype in ((8, torch.bfloat16), (10, torch.float16), (10, torch.bfloat16)):
        work = Workload(CASES[f"direct-{order}"], True, 131, dtype, 42)
        for variant in ("native", "fp32 destination", "fp32 arithmetic"):
            if variant != "native":
                work.grads = (torch.zeros_like(work.inputs[0], dtype=torch.float32),)
            if variant == "fp32 arithmetic":
                work.inputs = (work.inputs[0].float(),)
                work.seeds = (work.seeds[0].float(),)
            work.backward()
            grad = work.gradient().to(dtype)
            errors = [error(grad[:, i], work.dx[:, i])["l2"] for i in range(3)]
            print(work.case.name, dtype, variant, "dx/dy/dz relative L2", *[f"{e:.5g}" for e in errors])


def compare_ones(label, x, out, reference, phase, *, rtol, atol, literal=None):
    if phase == "backward":
        out = torch.autograd.grad(out.sum(), x)[0]
        reference = torch.autograd.grad(reference.sum(), x)[0]
    mismatch = ~torch.isclose(out, reference, rtol=rtol, atol=atol)
    if not mismatch.any():
        return
    cpu = x.detach().cpu().double().requires_grad_()
    name, order = label.split("-")
    order = int(order)
    exact = _spherical_harmonics(order, *cpu.unbind(-1))
    if name == "direct":
        exact = exact[..., order**2 :]
    if phase == "backward":
        exact = torch.autograd.grad(exact.sum(), cpu)[0]
    stats = error(out, exact.detach())
    print(
        label, phase, x.dtype, tuple(x.shape), f"{int(mismatch.sum())}/{out.numel()} outside upstream limits"
    )
    print(
        "  relative L2 vs e3nn FP64",
        stats["l2"],
        "upstream comparator",
        error(reference, exact.detach())["l2"],
    )
    # Preserve the local discrepancies even when one implementation has
    # smaller aggregate error. Only print coordinates outside the thresholds.
    for index in mismatch.nonzero().tolist():
        key = tuple(index)
        print(
            " ",
            key,
            "result / comparator / FP64",
            float(out[key].detach()),
            float(reference[key].detach()),
            float(exact[key].detach()),
        )
    if literal is not None and x.dtype == torch.float64:
        rounded = quantized(literal)(cpu)
        if phase == "backward":
            rounded = torch.autograd.grad(rounded.sum(), cpu)[0]
        residual = error(out, rounded.detach())["l2"]
        print("  relative L2 vs materialized-coefficient polynomial", residual)
        assert residual < 1e-11


def rounding(single_order):
    """Replay upstream RNG order, including draws for cases we do not evaluate."""
    from equitriton.sph_harm import bindings
    from equitriton.sph_harm.direct import triton_spherical_harmonic

    # test_correctness.py seeds last during full collection. Selecting
    # only the direct test module instead leaves its own seed in effect.
    torch.manual_seed(316165 if single_order else 3125161)
    shapes = [(512, 3), (128, 16, 3), (256, 8, 8, 3)]
    for phase in ("forward", "backward"):
        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            for shape in shapes:
                for order in [single_order] if single_order else range(1, 11):
                    x = torch.rand(shape, device="cuda", dtype=dtype, requires_grad=True)
                    if order < 7 or dtype in (torch.float16, torch.bfloat16):
                        continue
                    mirror = import_module(f"equitriton.sph_harm.direct.y_{order}")._torch_fwd
                    compare_ones(
                        f"direct-{order}",
                        x,
                        triton_spherical_harmonic(order, x),
                        mirror(x),
                        phase,
                        rtol=1e-3,
                        atol=1e-5,
                        literal=mirror,
                    )
    if single_order:
        return
    for shape in shapes:  # test_bound_kernel
        for _ in range(4):
            torch.rand(shape, device="cuda")
    for shape in shapes:  # FP32 part of test_correctness_fwd_bwd
        for order, name in enumerate(bindings.__all__, start=1):
            x = torch.rand(shape, device="cuda", requires_grad=True)
            xyz = x.unbind(-1)
            compare_ones(
                f"cumulative-{order}",
                x,
                getattr(bindings, name).apply(*xyz),
                _spherical_harmonics(order, *xyz),
                "backward",
                rtol=1e-4,
                atol=1e-6,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe", choices=["reference", "rounding", "narrow"])
    parser.add_argument(
        "--order", type=int, choices=range(7, 11), help="isolate one upstream rounding test group"
    )
    args = parser.parse_args()
    os.environ.pop("PATCH_E3NN", None)
    arm = "ref" if args.probe == "reference" else "vtc"
    sys.path.insert(0, str(ROOT / f"equitriton-{arm}" / "src"))
    if args.probe == "rounding":
        rounding(args.order)
    elif args.probe == "narrow":
        narrow()
    else:
        reference()
