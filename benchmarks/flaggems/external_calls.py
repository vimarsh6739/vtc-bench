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
    "asin_kernel": "asin",
    "atan_kernel": "atan",
    "_atan_dense": "atan",
    "atan2_kernel": "atan2",
    "angle_func": "angle",
    "atanh_func": "atanh",
    "tan_func": "tan",
    "sinh_kernel": "sinh",
    "pow_func": "pow",
    "pow_func_tensor_scalar": "pow",
    "pow_func_scalar_tensor": "pow",
}


def probe(name):
    from flag_gems.utils.vtc import pointwise_vjp

    op = CASES[name]
    fn = getattr(import_module("flag_gems.ops." + op), name)
    x = torch.linspace(0.1, 0.85, 137, device="cuda")
    y = x.flip((0,)).contiguous() + 0.5
    seed = torch.linspace(-1.0, 1.0, 137, device="cuda")
    if name in ("atan2_kernel", "pow_func", "angle_func"):
        args = (x, y)
    elif name == "pow_func_tensor_scalar":
        args = (x, 1.25)
    elif name == "pow_func_scalar_tensor":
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
            else getattr(torch, op)(*ref)
        )
    )
    expected = torch.autograd.grad(gold, [ref[i] for i in active], seed.cpu().double())
    if name == "_atan_dense":
        out = torch.empty_like(x)
        fn[(2,)](x, out, x.numel(), False, 128)
    else:
        out = fn(*args)
    torch.testing.assert_close(out.cpu(), gold.float(), rtol=3e-6, atol=1e-7)
    if name == "_atan_dense":
        dx = torch.zeros_like(x)
        reverse = vtc.autodiff(fn, fast_math=True, zeroed_grad_args=("A",))
        reverse[(2,)](
            vtc.Duplicated(x, dx),
            vtc.DuplicatedNoNeed.from_seed(seed),
            x.numel(),
            False,
            128,
        )
        actual = (dx,)
    else:
        actual = pointwise_vjp(fn, seed, *args, active=active)
    for dx, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(dx.cpu(), reference.float(), rtol=3e-6, atol=1e-7)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=(*CASES, "all"))
    selection = parser.parse_args().name
    for name in (CASES if selection == "all" else [selection]):
        try:
            probe(name)
        except RuntimeError as exc:
            if "no reverse derivative for external function" not in str(exc):
                raise
            print(name, str(exc).splitlines()[-1], flush=True)
            if selection != "all":
                raise
        else:
            print(name, "passes FP64", flush=True)
