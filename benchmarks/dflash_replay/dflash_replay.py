"""Use the two-key Triton attention kernel directly in a PyTorch training step."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
import vtc


@triton.jit
def serve(q, k, v, out):
    i = tl.arange(0, 2)
    weights = tl.softmax(tl.load(q) * tl.load(k + i))
    tl.store(out, tl.sum(weights * tl.load(v + i), 0))


def query_args(inputs, outputs, dinputs, doutputs):
    q, k, v = inputs
    return (vtc.Duplicated(q, dinputs[0]), vtc.Const(k), vtc.Const(v),
            vtc.Duplicated(outputs[0], doutputs[0]))


one_warp = triton.heuristics({"num_warps": lambda _: 1})


@vtc.torch.autograd(grid=(1,), vjp=(one_warp(vtc.autodiff(serve)), query_args))
def _draft_logit(q, k, v):
    out = torch.empty_like(q)
    serve[(1,)](q, k, v, out, num_warps=1)
    return out


def draft_logit(q, k, v):
    if q.shape != () or k.shape != (2,) or v.shape != (2,):
        raise ValueError("expected a scalar query, two keys and two values")
    if k.requires_grad or v.requires_grad:
        raise ValueError("this example differentiates only the query; pass fixed K and V")
    return _draft_logit(q, k.contiguous(), v.contiguous())


if __name__ == "__main__":
    q = torch.tensor(0.0, device="cuda", requires_grad=True)
    k = torch.tensor([-1.0, 1.0], device="cuda")
    v = torch.tensor([-2.0, 2.0], device="cuda")
    teacher = torch.tensor(0.9, device="cuda")

    logit = draft_logit(q, k, v)
    F.binary_cross_entropy_with_logits(logit, teacher).backward()
    replay = (torch.softmax(q * k, dim=0) * v).sum()
    reference, = torch.autograd.grad(F.binary_cross_entropy_with_logits(replay, teacher), q)
    torch.testing.assert_close(logit, replay)
    torch.testing.assert_close(q.grad, reference)
    torch.testing.assert_close(q.grad, torch.full_like(q, -0.8))

    compiled = torch.compile(draft_logit, fullgraph=True)
    loss = F.binary_cross_entropy_with_logits(compiled(q, k, v), teacher)
    torch.testing.assert_close(torch.autograd.grad(loss, q)[0], reference)

    q_next = q.detach() - q.grad
    after = draft_logit(q_next, k, v)
    torch.testing.assert_close(after, (torch.softmax(q_next * k, dim=0) * v).sum())
    print(f"dL/dq {q.grad.item():.3f}, P(token 1) {logit.sigmoid().item():.3f} -> {after.sigmoid().item():.3f}")
