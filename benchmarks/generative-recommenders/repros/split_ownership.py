"""Isolate the store proof from row assignment and tiling on split-lb/default."""

import argparse
import json
import sys
from pathlib import Path

import torch
import triton
import vtc


def run(dtype, dump_dir):
    from cases import make_case
    from generative_recommenders.ops.triton.triton_jagged_lb import _split_lb_vjp
    from measurement import measure

    case = make_case("split-lb", "default", dtype, 42, generated=True)
    x, oa, ob = case.tensors.values()
    leaf = x.double().requires_grad_()
    outputs = case.oracle(leaf, oa, ob)
    generator = torch.Generator().manual_seed(43)
    seeds = tuple(torch.randn(y.shape, generator=generator).to(dtype) for y in outputs)
    (gold,) = torch.autograd.grad(outputs, leaf, tuple(d.double() for d in seeds))
    x, oa, ob, da, db = (t.cuda() for t in (x, oa, ob, *seeds))
    n, width = x.shape
    batches = len(oa) - 1

    def check(dx):
        torch.testing.assert_close(dx.cpu().double(), gold, rtol=0, atol=0)
        torch.testing.assert_close((da.cpu(), db.cpu()), seeds, rtol=0, atol=0)

    def trial(packed, tile, warps, view):
        # A slice of a longer allocation has the same alignment, size and
        # strides. VTC dev38 requires full storage for the zeroed-store proof.
        storage = x.new_full((n + int(view), width), 1)
        dx = storage[:n] if view else storage
        grid = (
            (triton.cdiv(n, tile),)
            if packed
            else (triton.cdiv(len(da), tile) + triton.cdiv(len(db), tile),)
        )
        reverse = _split_lb_vjp[grid]
        args = (
            vtc.Duplicated(x, dx),
            vtc.Const(oa),
            vtc.Const(ob),
            vtc.DuplicatedNoNeed.from_seed(da),
            vtc.DuplicatedNoNeed.from_seed(db),
            len(da),
            len(db),
            batches,
            oa.stride(0),
            ob.stride(0),
            *x.stride(),
        )

        def launch():
            dx.zero_()
            return reverse(
                *args,
                D=width,
                SEARCH_STEPS=batches.bit_length(),
                BLOCK_N=tile,
                BLOCK_D=triton.next_power_of_2(width),
                ROW_ALIGN=(width | 16) & -(width | 16),
                num_rows=n,
                PACKED=packed,
                BLOCK_B=triton.next_power_of_2(batches) if packed else 0,
                num_warps=warps,
            )

        kernel = launch()
        check(dx)

        def call():
            launch()
            return dx

        times = measure(call, (), [kernel.name], "kernel", check, 17)
        if view:
            torch.testing.assert_close(storage[n:], torch.ones_like(storage[n:]))
        layout = "input" if packed else "output"
        if dump_dir:
            stem = (
                dump_dir
                / f"{dtype}-{layout}-{tile}r-{warps}w-{'view' if view else 'full'}"
            )
            for suffix in ("ttir", "ptx"):
                Path(f"{stem}.{suffix}").write_text(kernel.asm[suffix])
            Path(f"{stem}.cubin").write_bytes(kernel.asm["cubin"])
        return {
            "dtype": str(dtype),
            "layout": layout,
            "tile": tile,
            "warps": warps,
            "view": view,
            "atomic_ops_ttir": kernel.asm["ttir"].count("tt.atomic_rmw"),
            "stores_ttir": kernel.asm["ttir"].count("tt.store"),
            **times,
        }

    yield trial(False, 16, 2, False)
    for tile, warps in ((16, 2), (1, 4), (1, 1)):
        for view in (True, False):
            yield trial(True, tile, warps, view)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dump-dir", type=Path)
    opts = parser.parse_args()
    if opts.dump_dir:
        opts.dump_dir.mkdir(parents=True, exist_ok=True)
    path = Path(__file__).resolve()
    sys.path[:0] = [
        str(path.parents[1]),
        str(path.parents[3] / "generative-recommenders-vtc"),
    ]
    with torch.cuda.stream(torch.cuda.Stream()):
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            for result in run(dtype, opts.dump_dir):
                print(json.dumps(result))
