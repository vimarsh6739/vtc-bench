"""GroupNorm providers for Liger's own benchmark runner."""

import torch
import triton
import triton.language as tl
from liger_kernel.transformers.group_norm import LigerGroupNorm
import vtc


@triton.jit
def normalized_affine(x, w, b, N: tl.constexpr, EPS: tl.constexpr):
    mean = tl.sum(tl.sum(x, 1), 0) / N
    var = tl.sum(tl.sum(x * x, 1), 0) / N - mean * mean
    xhat = (x - mean) * tl.rsqrt(var + EPS)
    return xhat * w[:, None] + b[:, None]


@triton.jit
def group_primal(X, W, B, Y, GROUPS: tl.constexpr, K: tl.constexpr, H: tl.constexpr,
                 CK: tl.constexpr, SH: tl.constexpr, EPS: tl.constexpr):
    group = tl.program_id(0)
    channel = tl.arange(0, CK)
    space = tl.arange(0, SH)
    valid = (channel[:, None] < K) & (space[None, :] < H)
    offset = group * K * H + channel[:, None] * H + space[None, :]
    x = tl.load(X + offset, valid, 0).to(tl.float32)
    ci = (group % GROUPS) * K + channel
    w = tl.load(W + ci, channel < K, 0).to(tl.float32)
    b = tl.load(B + ci, channel < K, 0).to(tl.float32)
    tl.store(Y + offset, normalized_affine(x, w, b, K * H, EPS), valid)


def group_grid(x, weight, bias, groups, eps):
    return (x.shape[0] * groups,)


def group_shape(x, groups):
    k, h = x.shape[1] // groups, x.shape[2]
    return groups, k, h, triton.next_power_of_2(k), triton.next_power_of_2(h)


def group_forward(x, weight, bias, groups, eps):
    y = torch.empty_like(x)
    grid = group_grid(x, weight, bias, groups, eps)
    group_primal[grid](x, weight, bias, y, *group_shape(x, groups), eps)
    return y


def group_args(inputs, outputs, dinputs, doutputs):
    x, weight, bias, groups, eps = inputs
    return (vtc.Duplicated(x, dinputs[0]), vtc.Duplicated(weight, dinputs[1]), vtc.Duplicated(bias, dinputs[2]),
            vtc.Duplicated(outputs[0], doutputs[0]), *group_shape(x, groups), eps)


pointer_groupnorm = vtc.torch.autograd(group_forward, grid=group_grid, vjp=(vtc.autodiff(group_primal), group_args))


class ValueGroupNorm(torch.autograd.Function):
    """The tile-value ablation writes dx directly and only accumulates dw and db."""

    @staticmethod
    def forward(ctx, x, weight, bias, groups, eps):
        ctx.groups, ctx.eps = groups, eps
        ctx.save_for_backward(x, weight, bias)
        return group_forward(x, weight, bias, groups, eps)

    @staticmethod
    def backward(ctx, dy):
        from groupnorm_values import value_kernel

        x, weight, bias = ctx.saved_tensors
        dx, dw, db = torch.empty_like(x), torch.zeros_like(weight), torch.zeros_like(bias)
        k, h = x.shape[1] // ctx.groups, x.shape[2]
        kernel = value_kernel(group_primal, x.dtype, ctx.groups, k, h, ctx.eps, x.device.index)
        kernel[(x.shape[0] * ctx.groups, 1, 1)](x, weight, bias, dy.contiguous(), dx, dw, db)
        return dx, dw, db, None, None


class ADGroupNorm(LigerGroupNorm):
    def __init__(self, *args, value_vjp, **kwargs):
        super().__init__(*args, **kwargs)
        self.value_vjp = value_vjp

    def forward(self, x):
        if x.ndim < 3 or x.shape[1] != self.num_channels:
            raise ValueError("expected (batch, num_channels, spatial...)")
        tile = x.contiguous().reshape(x.shape[0], x.shape[1], -1)
        apply = ValueGroupNorm.apply if self.value_vjp else pointer_groupnorm
        return apply(tile, self.weight, self.bias, self.num_groups, self.variance_epsilon).reshape_as(x)


if __name__ == "__main__":
    torch.manual_seed(51)
    for n, c, h, groups in [(3, 30, 47, 10), (2, 4096, 512, 1024)]:
        x = torch.randn(n, c, h, device="cuda", requires_grad=True)
        seed = torch.randn_like(x)
        for value_vjp in (False, True):
            layer = ADGroupNorm(c, groups, value_vjp=value_vjp).to(x.device)
            y = layer(x)
            xs = (x, layer.weight, layer.bias)
            refs = tuple(t.detach().double().requires_grad_() for t in xs)
            reference = torch.nn.functional.group_norm(refs[0], groups, *refs[1:], layer.variance_epsilon)
            expected = torch.autograd.grad(reference, refs, seed.double())
            for a, b in zip((y, *torch.autograd.grad(y, xs, seed)), (reference, *expected)):
                torch.testing.assert_close(a.double(), b, atol=5e-5 * b.abs().max().item(), rtol=5e-5)
        print("Passed primal and input, scale and bias gradients", (n, c, h))
