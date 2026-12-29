"""Fixed input probes for compiler limitations and their caller-side controls."""

import argparse
from importlib import import_module
from pathlib import Path
import sys

import torch
import vtc


def library(arm):
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / ("flaggems-" + arm) / "src"))
    import flag_gems

    if Path(flag_gems.__file__).resolve().parents[1] != Path(sys.path[0]):
        raise RuntimeError("Wrong FlagGems checkout")


def masked(name):
    library("ref")
    from flag_gems.ops._masked_softmax import _masked_softmax_kernel as primal

    x = torch.randn((20, 17), device="cuda")
    mask = torch.rand_like(x) > 0.65
    mask[:, 0] = False
    out = torch.empty_like(x)
    seed = torch.randn_like(x)
    ref = x.cpu().double().requires_grad_()
    value = torch.softmax(ref.masked_fill(mask.cpu(), -torch.inf), 1)
    (grad,) = torch.autograd.grad(value, ref, seed.cpu().double())
    if name == "byte_saved":
        mask = mask.view(torch.uint8)
    saved = name != "bool_combined"
    primal[(20,)](x, mask, out, 17, 1, 32)
    torch.testing.assert_close(out.cpu(), value.float())
    dx = torch.zeros_like(x)
    reverse = vtc.autodiff(
        primal,
        fast_math=True,
        strong_zero=True,
        saved_output_args=("output_ptr",) if saved else (),
        zeroed_grad_args=("input_ptr",),
    )
    output = (
        vtc.Duplicated(out, seed) if saved else vtc.DuplicatedNoNeed.from_seed(seed)
    )
    reverse[(20,)](vtc.Duplicated(x, dx), vtc.Const(mask), output, 17, 1, 32)
    torch.testing.assert_close(dx.cpu(), grad.float())


def scaled(name):
    library("ref" if name == "scaled_runtime" else "vtc")
    from flag_gems.ops.scaled_softmax import scaled_softmax_forward_kernel

    fn = scaled_softmax_forward_kernel.jit_function
    x = torch.randn((1, 2, 11, 72), device="cuda", dtype=torch.float16)
    dy = torch.randn_like(x)
    y = torch.empty_like(x)
    dx = torch.zeros_like(x)
    opts = dict(BLOCK_Q=4, BLOCK_K=32, num_warps=4)
    params = (0.75, *x.shape[-2:], *x.stride()[:-1])
    grid = (3, 2, 1)
    fn[grid](y, x, *params, **opts)
    ref = x.cpu().double().requires_grad_()
    value = torch.softmax(ref * 0.75, -1)
    (grad,) = torch.autograd.grad(value, ref, dy.cpu().double())
    reverse = vtc.autodiff(
        fn,
        fast_math=True,
        strong_zero=True,
        zeroed_grad_args=("input_ptr",),
        saved_output_args=("output_ptr",),
    )
    reverse[grid](vtc.Duplicated(y, dy), vtc.Duplicated(x, dx), *params, **opts)
    for got, want in ((y, value), (dx, grad)):
        error = got.cpu().double() - want
        assert error.norm() / want.norm() <= 0.002
        assert error.abs().max() / want.abs().max() <= 0.005


def sign_or_div(name):
    # Obtain a generated tensor entry directly from the unmodified source.
    library("ref")
    mod = import_module("flag_gems.ops." + name)
    dtype = torch.float64 if name == "div" else torch.float32
    x = torch.linspace(0.25, 0.75, 127, device="cuda", dtype=dtype)
    seed = torch.randn_like(x)
    dx = torch.zeros_like(x)
    out = torch.empty_like(x)
    point = x.cpu().double().requires_grad_()
    if name == "div":
        fn = mod.real_div_tensor
        y = x.flip((0,))
        values = (y, mod.kernel_dtype(dtype), False, False, 0)
        ref = point / y.cpu().double()
    else:
        fn = mod.neg_func
        values = ()
        ref = -point
    (grad,) = torch.autograd.grad(ref, point, seed.cpu().double())
    fn(x, *values, out0=out)
    torch.testing.assert_close(out.cpu(), ref.to(dtype))
    # Materialize the same rank-one launch used in the operator.
    entry = next(v for v in fn._materialization_cache.values() if v.ndim == 1)
    kernel = entry.jit_function
    rev = vtc.autodiff(kernel, fast_math=True, zeroed_grad_args=(kernel.arg_names[0],))

    class Binder:
        def __getitem__(self, grid):
            def launch(*args, **meta):
                params = args[2 + len(values) :]
                return rev[grid](
                    vtc.Duplicated(x, dx),
                    *[vtc.Const(v) for v in values],
                    vtc.DuplicatedNoNeed.from_seed(seed),
                    *params,
                    **meta,
                )

            return launch

    from types import FunctionType

    globals_ = dict(entry.wrapper.__globals__)
    for key, v in globals_.items():
        if v is entry.entry:
            globals_[key] = Binder()
    wrapper = FunctionType(entry.wrapper.__code__, globals_)
    wrapper(x, *values, out0=out)
    torch.testing.assert_close(dx.cpu(), grad.to(dtype))


def nan_count(name):
    """Compare the same short reduction across primal spellings."""
    library("ref" if name in {"nanmean_cast", "nansum_runtime"} else "vtc")
    x = torch.tensor([[float("nan"), 1.0, -2.0], [0.0, 3.0, 5.0]], device="cuda")
    seed = torch.tensor([1.25, -0.5], device=x.device)
    y = torch.empty_like(seed)
    dx = torch.zeros_like(x)
    ref = x.cpu().double().requires_grad_()
    if name.startswith("nanmean"):
        from flag_gems.ops.nanmean import nanmean_dim_inner_kernel as kernel

        point_first = True
        value = torch.nanmean(ref, -1)
    else:
        from flag_gems.ops.nansum import nansum_dim_kernel_inner as kernel

        point_first = False
        if name == "nansum_inf":
            seed[0] = torch.inf
        value = torch.nansum(ref, -1)
    (want,) = torch.autograd.grad(value, ref, seed.cpu().double())
    params = (2, 3, 2, 4)
    fn = kernel.jit_function
    fn[(1,)](*((x, y) if point_first else (y, x)), *params)
    torch.testing.assert_close(y.cpu(), value.float())
    reverse = vtc.autodiff(
        fn, fast_math=True, zeroed_grad_args=(fn.arg_names[0 if point_first else 1],)
    )
    inp = vtc.Duplicated(x, dx)
    out = vtc.DuplicatedNoNeed.from_seed(seed)
    reverse[(1,)](*((inp, out) if point_first else (out, inp)), *params)
    print("Masked input", dx[0, 0].item(), "PyTorch", want[0, 0].item())
    torch.testing.assert_close(dx.cpu(), want.float(), equal_nan=True)


def packed_cross(name):
    library("ref" if name == "cross_split" else "vtc")
    from flag_gems.ops.linalg_cross import _linalg_cross_complex_contiguous_kernel

    fn = _linalg_cross_complex_contiguous_kernel.jit_function
    x, y, seed = (torch.randn((5, 3, 2), device="cuda") for _ in range(3))
    z = torch.empty_like(x)
    a, b = (t.cpu().double().requires_grad_() for t in (x, y))
    ref = torch.view_as_real(
        torch.linalg.cross(torch.view_as_complex(a), torch.view_as_complex(b))
    )
    gold = torch.autograd.grad(ref, (a, b), seed.cpu().double())
    dx, dy = (torch.zeros_like(x) for _ in range(2))
    fn[(1,)](x, y, z, 5, 32)
    torch.testing.assert_close(z.cpu(), ref.float())
    reverse = vtc.autodiff(
        fn, fast_math=True, zeroed_grad_args=("input_ptr", "other_ptr")
    )
    reverse[(1,)](
        vtc.Duplicated(x, dx),
        vtc.Duplicated(y, dy),
        vtc.DuplicatedNoNeed.from_seed(seed),
        5,
        32,
    )
    for got, want in zip((dx, dy), gold):
        torch.testing.assert_close(got.cpu(), want.float())


def rounded_lse(name):
    arm = name.split("_")[-1]
    library(arm)
    from flag_gems.ops.logsumexp import logsumexp

    if arm == "ref":
        from flag_gems.ops.logsumexp import logsumexp_backward as vjp
    else:
        from flag_gems.ops.logsumexp import logsumexp_primal_vjp as vjp
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        torch.manual_seed(2468)
        x = torch.randn((32, 17), dtype=dtype, device="cuda") * 30
        x[0] = float("-inf")
        y = logsumexp(x, 1, True)
        g = torch.randn_like(y)
        a = x.cpu().double().requires_grad_()
        ref = torch.logsumexp(a, 1, True)
        (gold,) = torch.autograd.grad(ref, a, g.cpu().double())
        dx = vjp(g, x, y, 1, True).cpu().double()
        assert dx[0].isnan().all() and gold[0].isnan().all()
        error = (dx - gold)[1:]
        print(
            arm,
            dtype,
            "relative L2",
            float(error.norm() / gold[1:].norm()),
            "peak absolute",
            float(error.abs().max()),
        )
        if arm == "vtc":
            torch.testing.assert_close(dx.to(dtype), gold.to(dtype), equal_nan=True)


CASES = {
    "lse_ref": rounded_lse,
    "lse_vtc": rounded_lse,
    "cross_split": packed_cross,
    "cross_gather": packed_cross,
    "nanmean_cast": nan_count,
    "nanmean_selected": nan_count,
    "nansum_runtime": nan_count,
    "nansum_static": nan_count,
    "nansum_inf": nan_count,
    "bool_saved": masked,
    "byte_saved": masked,
    "bool_combined": masked,
    "scaled_runtime": scaled,
    "scaled_static": scaled,
    "neg": sign_or_div,
    "div": sign_or_div,
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    case = parser.parse_args().case
    torch.manual_seed(42)
    CASES[case](case)
    if case != "lse_ref":
        print(f"{case} passed FP64")
