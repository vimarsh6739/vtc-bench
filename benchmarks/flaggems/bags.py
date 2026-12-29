"""Ragged embedding-bag reductions and auxiliary outputs."""

if __package__:
    from .contracts import Case, autograd_case
else:
    from contracts import Case, autograd_case

OPS = (
    "embedding_bag_sum",
    "embedding_bag_mean",
    "embedding_bag_max",
    "embedding_bag_weighted",
    "embedding_bag_sample",
    "embedding_bag_joint",
)


def make(op, config, rand, generated):
    import torch
    import flag_gems as fg

    key = op.removeprefix("embedding_bag_")
    mode = {"mean": 1, "max": 2}.get(key, 0)
    d = 73 if config == "tail" else 128
    vocab = 37 if config == "tail" else 128
    w = rand(vocab, d)
    w[2, 2] = w[1, 2] = 5.0
    length = 47 if config == "tail" else 256
    indices = torch.randint(vocab, (length,), dtype=torch.long)
    indices[:9] = torch.tensor([1, 2, 0, 2, 1, 1, 2, 0, 0])
    offsets = torch.tensor(
        [0, 7, 7, 9, 37]
        if config == "tail"
        else [0, 7, 7, 9, 37, 64, 96, 112, 128, 192]
    )
    sample = key in ("sample", "joint", "weighted")
    padding = -1 if key in ("sample", "joint") else 0
    inputs = dict(weight=w, indices=indices, offsets=offsets)
    if sample:
        inputs["sample"] = rand(length)
    active = {"sample": ("sample",), "joint": ("weight", "sample")}.get(
        key, ("weight",)
    )

    def forward(w, i, o, p=None):
        return fg._embedding_bag(w, i, o, False, mode, False, p, False, padding)

    def oracle(w, i, o, p=None):
        # The low-level CUDA ABI includes an owner for every sample,
        # even when a padding position does not enter the reduction.
        starts = [*o.tolist(), i.numel()]
        owners = torch.empty_like(i)
        counts = torch.empty_like(o)
        out = []
        winners = []
        for b, (lo, hi) in enumerate(zip(starts, starts[1:])):
            owners[lo:hi] = b
            live = i[lo:hi] != padding
            ids = i[lo:hi][live]
            counts[b] = len(ids)
            values = w[ids]
            if p is not None:
                values = values * p[lo:hi][live, None]
            if mode == 2:
                if len(ids):
                    result, select = values.max(0)
                    winners.append(ids[select])
                else:
                    result = values.sum(0)
                    winners.append(i.new_full((d,), -1))
            else:
                result = values.sum(0)
                if mode == 1:
                    result = result / max(len(ids), 1)
            out.append(result)
        return (
            torch.stack(out),
            owners,
            counts,
            torch.stack(winners) if winners else i.new_empty(0),
        )

    if generated and key != "sample":
        return autograd_case(inputs, active, forward, oracle)

    def backward(xs, ys, dy):
        w, i, o = xs[:3]
        p = xs[3] if sample else None
        _, owner, counts, winner = ys
        results = []
        if "weight" in active:
            results.append(
                fg._embedding_bag_dense_backward(
                    dy[0], i, owner, counts, winner, vocab, False, mode, p, padding
                )
            )
        if "sample" in active:
            results.append(
                fg._embedding_bag_per_sample_weights_backward(
                    dy[0], w, i, o, owner, mode, padding
                )
            )
        return tuple(results)

    return Case(
        inputs, active, forward, oracle, backward, handwritten_launches=len(active)
    )
