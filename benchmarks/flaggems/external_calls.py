"""Exercise individual unmodified FlagGems definitions with external math calls."""

import argparse
from importlib import import_module
from pathlib import Path
import sys

import torch
import vtc

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "flaggems-vtc" / "src"))

CASES = {
    "_erfc_kernel": "special_erfc",
    "special_erfcx_func": "special_erfcx",
    "acos_kernel": "acos",
    "acos_inplace": "acos_",
    "arccos_kernel": "arccos",
    "arcsin_kernel": "arcsin",
    "arctan_func": "arctan_",
    "arctan2_kernel": "arctan2",
    "_arctanh_kernel": "arctanh",
    "_arctanh_strided_kernel": "arctanh",
    "arccosh_kernel": "arccosh",
    "arccosh_stable_kernel": "arccosh",
    "asin_kernel": "asin",
    "atan_kernel": "atan",
    "_atan_dense": "atan",
    "atan2_kernel": "atan2",
    "angle_func": "angle",
    "atanh_func": "atanh",
    "tan_func": "tan",
    "sinh_kernel": "sinh",
    "lgamma_func": "lgamma_",
    "float_power_func": "float_power_",
    "float_power_func_tensor_scalar": "float_power_",
    "float_power_tensor_tensor_func": "float_power_",
    "float_power_tensor_scalar_func": "float_power_",
    "float_power_scalar_tensor_func": "float_power_",
    "pow_func": "pow",
    "pow_func_tensor_scalar": "pow",
    "pow_func_scalar_tensor": "pow",
}


def probe(name):
    from flag_gems.utils.vtc import pointwise_vjp

    op = CASES[name]
    if name == "acos_inplace":
        name = "acos_kernel"
    fn = getattr(import_module("flag_gems.ops." + op), name)
    x = torch.linspace(0.1, 0.85, 137, device="cuda")
    if op == "float_power_" and name.endswith("_func") and name != "float_power_func":
        x = x.double()
    if op == "arccosh":
        x = x + 1.0
    y = x.flip((0,)).contiguous() + 0.5
    seed = torch.linspace(-1.0, 1.0, 137, device="cuda")
    seed = seed.to(x.dtype)
    if name in (
        "arctan2_kernel",
        "atan2_kernel",
        "pow_func",
        "angle_func",
        "float_power_func",
        "float_power_tensor_tensor_func",
    ):
        args = (x, y)
    elif name in (
        "pow_func_tensor_scalar",
        "float_power_func_tensor_scalar",
        "float_power_tensor_scalar_func",
    ):
        args = (x, 1.25)
    elif name in ("pow_func_scalar_tensor", "float_power_scalar_tensor_func"):
        args = (1.25, x)
    else:
        args = (x,)
    active = tuple(i for i, a in enumerate(args) if isinstance(a, torch.Tensor))
    ref = tuple(
        a.cpu().double().requires_grad_() if i in active else a
        for i, a in enumerate(args)
    )
    gold = (
        torch.atan2(ref[1], ref[0])
        if name == "angle_func"
        else (
            getattr(torch.special, op.removeprefix("special_"))(*ref)
            if op.startswith("special_")
            else getattr(torch, op.rstrip("_"))(*ref)
        )
    )
    expected = torch.autograd.grad(gold, [ref[i] for i in active], seed.cpu().double())
    if name in (
        "_atan_dense",
        "_arctanh_kernel",
        "_arctanh_strided_kernel",
        "arccosh_kernel",
        "arccosh_stable_kernel",
    ):
        out = torch.empty_like(x)
        launch = {
            "_atan_dense": (False, 128),
            "_arctanh_kernel": (False, False, False, 128),
            "_arctanh_strided_kernel": (128, 1, 1, 1, x.numel(), 1, 1, 1, 1),
            "arccosh_kernel": (128,),
            "arccosh_stable_kernel": (128,),
        }[name]
        fn[(2,)](x, out, x.numel(), *launch)
    else:
        out = fn(*args)
    torch.testing.assert_close(out.cpu(), gold.to(x.dtype), rtol=3e-6, atol=1e-7)
    if name in (
        "_atan_dense",
        "_arctanh_kernel",
        "_arctanh_strided_kernel",
        "arccosh_kernel",
        "arccosh_stable_kernel",
    ):
        dx = torch.zeros_like(x)
        reverse = vtc.autodiff(fn, fast_math=True, zeroed_grad_args=(fn.arg_names[0],))
        reverse[(2,)](
            vtc.Duplicated(x, dx),
            vtc.DuplicatedNoNeed.from_seed(seed),
            x.numel(),
            *launch,
        )
        actual = (dx,)
    else:
        actual = pointwise_vjp(fn, seed, *args, active=active)
    for dx, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(
            dx.cpu(), reference.to(x.dtype), rtol=3e-6, atol=1e-7
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=(*CASES, "all"))
    selection = parser.parse_args().name
    for name in (CASES if selection == "all" else [selection]):
        try:
            probe(name)
        except RuntimeError as exc:
            if "scf.while" in str(exc) and selection == "all":
                print(name, "could not reverse scf.while", flush=True)
                continue
            if "no reverse derivative for external function" not in str(exc):
                raise
            print(name, str(exc).splitlines()[-1], flush=True)
            if selection != "all":
                raise
        else:
            print(name, "passes FP64", flush=True)
