"""Finite-step Sinkhorn kernels on prepared squared-Euclidean geometry."""

import math
import sys

import torch
import triton

from common import Case, fp64, output


def make_case(root, op, generated, *, autotune=False):
    sys.path.insert(0, str(root / "src"))
    from drainsinkhorn import prepare_geometry
    from drainsinkhorn._geometry_jvp_triton import _jvp_transport, _jvp_update
    from drainsinkhorn._kernel_config import configured_kernel, preset_for_device

    update = op == "sink-update"
    b, n, m, d = 16, 131, 197, 2

    def rand(*shape):
        return torch.randn(*shape, device="cuda")

    p = prepare_geometry(rand(b, n, d) * 0.2, rand(b, m, d) * 0.2, autotune=autotune)
    x, y, xx, yy = p.x, p.y, p.x_squared, p.y_squared
    dx, dy = 0.02 * rand(*x.shape), 0.02 * rand(*y.shape)
    # Directional inputs for cached squared norms. Charge no repeated geometry
    # preparation to any individual half-step. Both sides see the same points.
    dxx, dyy = 2 * (x * dx).sum(-1), 2 * (y * dy).sum(-1)
    eps = torch.linspace(0.3, 0.6, b, device="cuda")
    deps = 0.02 * rand(b)
    g = 0.1 * rand(b, m) - eps[:, None] * math.log(m)
    if update:
        left, right = g, rand(b, n).softmax(-1)
        op_kernel = _jvp_update
    else:
        left, right = 0.1 * rand(b, n) - eps[:, None] * math.log(n), g
        op_kernel = _jvp_transport
    dl, dr = 0.02 * rand(*left.shape), 0.02 * rand(*right.shape)
    out, dout = output(b, n), output(b, n)
    inputs = x, y, xx, yy, dx, dy, dxx, dyy, left, right, dl, dr, eps, deps

    def grid(meta):
        return b, triton.cdiv(n, meta["BM"])

    kernel, options = configured_kernel(
        op_kernel,
        p.autotune,
        BM=16,
        BN=min(64, preset_for_device(x.device).ragged_bn),
        num_warps=4,
    )
    meta = dict(N=n, M=m, D=d, P=1, BP=1, DEVICE=x.device.index, WIDTH=b, **options)
    if generated:
        from drainsinkhorn._geometry_jvp_vtc import make_jvp

        differentiated = make_jvp(update, p.autotune)

    def launch():
        if generated:
            return differentiated(grid, *inputs, out, dout, **meta)
        fields = (left, dl, right, dr) if update else (left, right, dl, dr)
        return kernel[grid](x, y, xx, yy, dx, dy, *fields, eps, deps, out, dout, **meta)

    def primal(a, z, u, v, e):
        # Direct distances avoid using the kernel's norm expansion in the oracle.
        cost = (a[:, :, None] - z[:, None]).square().sum(-1)
        if update:
            log_mass = ((u[:, None] - cost) / e[:, None, None]).logsumexp(-1)
            return e[:, None] * (v.log() - log_mass)
        plan = ((u[:, :, None] + v[:, None] - cost) / e[:, None, None]).exp()
        return (plan * cost).sum(-1)

    ref, dref = torch.func.jvp(primal, fp64(x, y, left, right, eps), fp64(dx, dy, dl, dr, deps))
    return Case(inputs, launch, {"y": out, "dy": dout}, {"y": ref, "dy": dref})
