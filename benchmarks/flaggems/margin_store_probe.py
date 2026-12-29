"""Check for intermittent loss of the target gradient in the frozen hand kernel."""

from importlib import import_module
import os
from pathlib import Path
import sys

import torch


def run(m, n, c, p, reduction, trials):
    torch.manual_seed(42)
    scores = torch.randn(n, c).mul(4).round().div(4)
    # The same draw order and seed as the runner.
    torch.randn(n, c)
    labels = torch.randint(c, (n,))
    weights = torch.randn(c).abs() + 0.25
    seed = torch.randn(
        () if reduction else (n,), generator=torch.Generator().manual_seed(43)
    )
    x = scores.double().requires_grad_()
    loss = torch.nn.functional.multi_margin_loss(
        x, labels, p, 1.0, weights.double(), reduction="mean" if reduction else "none"
    )
    (gold,) = torch.autograd.grad(loss, x, seed.double())
    a, t, w, g, expected = [v.cuda() for v in (scores, labels, weights, seed, gold)]
    rows = torch.arange(n, device=a.device)

    def launch(single):
        if not single:
            return m.multi_margin_loss_backward(g, a, t, p, 1.0, w, reduction)
        z = torch.empty_like(a)
        m._multi_margin_loss_backward_kernel[(n,)](
            g,
            a,
            t,
            w,
            z,
            n,
            c,
            1.0,
            P=p,
            REDUCTION=reduction,
            HAS_WEIGHT=True,
            USE_DEVICE_ASSERT=m._USE_DEVICE_ASSERT,
            BLOCK_C=m._block_c(c),
            num_warps=1,
        )
        return z

    for single in (False, True):
        launch(single)
        wrong = torch.zeros_like(a, dtype=torch.int32)
        zeros = torch.zeros_like(t)
        for _ in range(trials):
            out = launch(single)
            bad = (out - expected).abs() > expected.abs() * 1e-5 + 1e-10
            wrong += bad
            zeros += (out[rows, t] == 0) & bad[rows, t]
        print(
            n,
            c,
            p,
            "one warp" if single else "default",
            "wrong entries",
            int(wrong.sum()),
            "zeroed targets",
            int(zeros.sum()),
            "affected rows",
            int((zeros > 0).sum()),
        )
        if single:
            assert not wrong.any()


if __name__ == "__main__":
    src = Path(__file__).resolve().parents[2] / "flaggems-ref" / "src"
    sys.path.insert(0, str(src))
    cache = Path(os.getenv("FLAGGEMS_CACHE_DIR", Path.home() / ".flaggems"))
    os.environ["FLAGGEMS_CACHE_DIR"] = str(cache / "vtc-bench" / "ref")
    m = import_module("flag_gems.ops.multi_margin_loss")
    assert Path(m.__file__).is_relative_to(src)
    for shape in ((512, 1024), (2048, 256), (67, 73)):
        for p, reduction in ((2, 1), (1, 0)):
            run(m, *shape, p, reduction, 96)
