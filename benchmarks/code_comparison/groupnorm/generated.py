import vtc

from common import forward, forward_kernel, grid, shape


def bind_args(inputs, outputs, dinputs, doutputs):
    x, w, b, groups, eps = inputs
    return (vtc.Duplicated(x, dinputs[0]), vtc.Duplicated(w, dinputs[1]),
            vtc.Duplicated(b, dinputs[2]), vtc.Duplicated(outputs[0], doutputs[0]),
            None, *shape(x, groups), eps, False)


@vtc.torch.autograd(grid=grid, vjp=(vtc.autodiff(forward_kernel), bind_args))
def groupnorm(x, w, b, groups, eps):
    y, _ = forward(x, w, b, groups, eps, keep_stats=False)
    return y
