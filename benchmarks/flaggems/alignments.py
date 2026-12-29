"""Compare CTC on the normalized probability simplex at the actual logits."""

if __package__:
    from .contracts import Case, JointVJP, autograd_case
else:
    from contracts import Case, JointVJP, autograd_case

OPS = ("ctc_rolling", "ctc_full", "cudnn_ctc", "ctc_loss", "ctc_concat")


def make(op, config, rand, generated):
    import importlib
    import torch
    import flag_gems as fg

    t, b, c, s = (12, 3, 7, 4) if config == "tail" else (16, 4, 16, 5)
    logits = rand(t, b, c)
    labels = 1 + torch.arange(b * s).view(b, s) % (c - 1)
    labels[:, 1] = labels[:, 0]
    ilens = t - torch.arange(b)
    tlens = s - torch.arange(b)
    if op in ("ctc_concat", "cudnn_ctc"):
        labels = torch.cat([a[:l] for a, l in zip(labels, tlens)])
    if op == "cudnn_ctc":
        return _cudnn(logits, labels.int(), ilens, tlens, s, generated)
    if op == "ctc_full":
        ilens.fill_(t)
    inputs = dict(
        logits=logits, targets=labels, input_lengths=ilens, target_lengths=tlens
    )

    def reference(x, y, i, l):
        return _alignment_sum(x, y, i, l)

    if op in ("ctc_rolling", "ctc_full"):
        api = importlib.import_module("flag_gems.ops.ctc_loss")

        def joint(x, y, i, l, seed):
            # Both sides begin at logits. The frozen training path uses
            # its regular full alpha history. Reverse of either inference
            # definition can work with the two-row scratch allocation.
            if generated:
                if op == "ctc_rolling":
                    return api._rolling_logits_vjp(x, y, i, l, l, 2 * s + 1, seed)
                return api._full_length_logits_vjp(x, y, l, l, 2 * s + 1, seed)
            normalized = fg.log_softmax(x, -1).requires_grad_()
            loss = fg.ctc_loss(normalized, y, i, l, reduction="none")
            return loss, torch.autograd.grad(loss, normalized, seed)[0]

        return JointVJP(inputs, ("logits",), joint, reference)

    opts = dict(handwritten_launches=2, generated_launches=2, kernel_scope=False)
    if generated:
        fn = importlib.import_module("flag_gems.ops.ctc_loss").ctc_loss_from_logits
        return autograd_case(inputs, ("logits",), fn, reference, **opts)

    def forward(x, y, i, l):
        nonlocal probs
        probs = fg.log_softmax(x, -1).requires_grad_()
        return fg.ctc_loss(probs, y, i, l, reduction="none")

    def backward(xs, ys, dy):
        # The ATen-style callback already returns the projected gradient.
        return torch.autograd.grad(ys, probs, dy, retain_graph=True)

    probs = None
    return Case(inputs, ("logits",), forward, reference, backward, **opts)


def _alignment_sum(x, labels, steps, lengths):
    """Sum paths with logaddexp, omitting unreachable states and repeated skips."""
    import torch

    logp = x.log_softmax(-1)
    batches = labels.split(lengths.tolist()) if labels.ndim == 1 else labels
    losses = []
    for b, (target, n, length) in enumerate(zip(batches, steps, lengths, strict=True)):
        sequence = [0]
        for label in target[:length].tolist():
            sequence.extend([label, 0])
        prev = {0: x.new_zeros(())}
        for row in logp[:n, b]:
            cur = {}
            for i, c in enumerate(sequence):
                starts = [i, i - 1]
                if i >= 2 and c and c != sequence[i - 2]:
                    starts.append(i - 2)
                terms = [prev[j] for j in starts if j in prev]
                if terms:
                    cur[i] = row[c] + torch.logsumexp(torch.stack(terms), dim=0)
            prev = cur
        final = [prev[j] for j in (len(sequence) - 1, len(sequence) - 2) if j in prev]
        losses.append(-torch.logsumexp(torch.stack(final), dim=0))
    return torch.stack(losses)


def _cudnn(logits, labels, ilens, tlens, s, generated):
    import importlib
    import torch
    import triton
    import flag_gems as fg

    api = importlib.import_module("flag_gems.ops.cudnn_ctc_loss")
    offsets = tlens.cumsum(0) - tlens
    inputs = dict(
        logits=logits,
        targets=labels,
        input_lengths=ilens,
        target_lengths=tlens,
        target_offsets=offsets,
    )

    def reference(x, y, i, l, o):
        return _alignment_sum(x, y, i, l)

    def step(x, y, i, l, o, seed):
        states = 2 * s + 1
        if generated:
            return api._joint_from_logits(x, y, i, l, o, states, seed)
        score = fg.log_softmax(x, -1)
        t, b, c = x.shape
        block = triton.next_power_of_2(states)
        loss = x.new_empty(b)
        alpha = x.new_empty((b, t, block))
        dx = torch.empty_like(score)
        api.cudnn_ctc_loss_forward_kernel[(b,)](
            score,
            y,
            i,
            l,
            o,
            loss,
            alpha,
            t,
            b,
            c,
            states,
            0,
            block,
            api._NUM_STAGES,
            **api._launch_params(block),
        )
        api._launch_backward(
            score, y, i, l, o, loss, alpha, dx, t, b, c, states, 0, True
        )
        # Native ATen multiplies the unweighted callback result by the cotangent.
        return loss, dx * seed[None, :, None]

    return JointVJP(inputs, ("logits",), step, reference)
