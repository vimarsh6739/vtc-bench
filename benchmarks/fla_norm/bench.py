"""Time both normalizations and pullbacks at FLA's Kimi Delta Attention boundary."""
import argparse
import csv
import random
from pathlib import Path
from statistics import median

import torch
import triton
from fla.modules.norm.l2norm import l2norm_bwd, l2norm_fwd, l2norm_fwd_kernel, l2norm_fwd_kernel_row
from vtc import Const, Duplicated, DuplicatedNoNeed, autodiff

EPS = 1e-6
DTYPE = {torch.bfloat16: 'bf16', torch.float16: 'fp16', torch.float32: 'fp32'}
METHODS = ('fla', 'combined', 'paired-fla', 'paired-ad', 'paired-ad-finite', 'paired-ad-fold')


def prepare(method, xs, seeds, bt, warps, backward):
    """Return setup and one Q/K launch. Setup is outside the timed CUDA graph."""
    rows, width = xs[0].numel() // xs[0].shape[-1], xs[0].shape[-1]
    bd = triton.next_power_of_2(width)
    if method == 'combined':
        # Match upstream l2norm_fwd dispatch. Only the handwritten side autotunes.
        row = width > 512
        reverse = autodiff((l2norm_fwd_kernel_row if row else l2norm_fwd_kernel).fn)
        grid = (rows if row else triton.cdiv(rows, bt),)
        runtime_size = Const(width if row else rows)
        options = dict(BD=bd, num_warps=warps)
        if not row:
            options.update(D=width, BT=bt)
        output = DuplicatedNoNeed if backward else Duplicated
        ys = [torch.empty_like(x) for x in xs]
        rs = [torch.empty(x.shape[:-1], device=x.device, dtype=torch.float32) for x in xs]
        grads = [torch.empty_like(x) for x in xs]
        shadows = [torch.empty_like(x) for x in xs]

        def reset():
            for dx, dy, seed in zip(grads, shadows, seeds):
                dx.zero_()
                dy.copy_(seed)

        def launch():
            for x, dx, y, dy, r in zip(xs, grads, ys, shadows, rs):
                reverse[grid](Duplicated(x, dx), output(y, dy), Const(r), Const(EPS), runtime_size, **options)
            return tuple(grads) if backward else (*ys, *rs, *grads)

        return reset, launch

    if method == 'fla':
        def forward():
            return tuple(zip(*(l2norm_fwd(x, eps=EPS) for x in xs)))

        saved = forward() if backward else None

        def launch():
            ys, rs = saved if backward else forward()
            grads = tuple(l2norm_bwd(y, r, d, eps=EPS) for y, r, d in zip(ys, rs, seeds))
            return grads if backward else (*ys, *rs, *grads)

        return None, launch

    # The paired saved-state experiments are separate from the upstream comparison.
    from kernels import normalize_pair, paired_backward, saved_pullback

    saved = normalize_pair(*xs, EPS, bt, warps) if backward else None
    grid = (triton.cdiv(rows, bt), 2)
    if method != 'paired-fla':
        kernel = saved_pullback(rows, width, DTYPE[xs[0].dtype], bt, warps,
                                method != 'paired-ad', method == 'paired-ad-fold')

    def launch():
        ys, rs = saved if backward else normalize_pair(*xs, EPS, bt, warps)
        grads = tuple(torch.empty_like(x) for x in xs)
        if method == 'paired-fla':
            paired_backward[grid](*ys, *rs, *seeds, *grads, EPS, rows, width, bd, bt, num_warps=warps)
        else:
            kernel[(*grid, 1)](*ys, *rs, *seeds, *grads)
        return grads if backward else (*ys, *rs, *grads)

    return None, launch


def reference(xs, seeds):
    out, rs, grads = [], [], []
    for x, seed in zip(xs, seeds):
        z = x.double().requires_grad_()
        r = torch.rsqrt(z.square().sum(-1) + EPS)
        y = z * r[..., None]
        g, = torch.autograd.grad(y, z, seed.double())
        out.append(y.detach())
        rs.append(r.detach())
        grads.append(g)
    return *out, *rs, *grads


def make_inputs(shape, dtype, seed):
    torch.manual_seed(seed)
    xs = [torch.randn(shape, device='cuda', dtype=dtype) for _ in range(2)]
    for x in xs:
        rows = x.view(-1, shape[-1])
        rows[0].zero_()
        rows[1].mul_(1e-5)
    seeds = [torch.randn_like(x) for x in xs]
    return xs, seeds


def check(values, truth, dtype):
    # Normalize each row separately, so near-zero rows with gradients ~1000
    # don't hide errors elsewhere. Also check absolute error for exact-zero rows.
    errors = []
    for value, expected in zip(values, truth, strict=True):
        diff = (value.double() - expected).reshape(-1, value.shape[-1])
        denom = expected.reshape_as(diff).norm(dim=1).clamp_min(1e-8)
        worst = (diff.norm(dim=1) / denom).amax().item()
        assert worst <= {torch.float32: 2e-5, torch.float16: .002, torch.bfloat16: .015}[dtype], worst
        errors.append(worst)
    return errors


def time_graphs(methods, repeats, seed, truth, dtype):
    graphs, resets, outputs = {}, {}, {}
    for name, calls in methods.items():
        for reset, launch in calls:
            if reset is not None:
                reset()
            check(launch(), truth, dtype)
        if calls[0][0] is not None:
            resets[name] = torch.cuda.CUDAGraph()
            with torch.cuda.graph(resets[name]):
                for reset, _ in calls:
                    reset()
            resets[name].replay()
        graphs[name] = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graphs[name]):
            outputs[name] = [launch() for _, launch in calls]
        graphs[name].replay()
        for values in outputs[name]:
            check(values, truth, dtype)

    torch.cuda.synchronize()
    samples = {name: [] for name in methods}
    rng = random.Random(seed)
    for i in range(30 + repeats):
        order = list(graphs)
        rng.shuffle(order)
        for name in order:
            if name in resets:
                resets[name].replay()
            a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            a.record()
            graphs[name].replay()
            b.record()
            b.synchronize()
            if i >= 30:
                samples[name].append(a.elapsed_time(b) * 1000 / len(methods[name]))
    return samples, outputs


SHAPES = {
    'tail60': ((1, 63, 1, 60), torch.float32),
    'tail512': ((1, 65, 2, 512), torch.float16),
    'tail513': ((1, 65, 2, 513), torch.bfloat16),
    'kda-short': ((1, 128, 16, 128), torch.bfloat16),
    'kda-long': ((1, 2048, 16, 128), torch.bfloat16),
    'wide': ((1, 1024, 4, 1024), torch.float16),
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--cases', nargs='+', choices=SHAPES, default=list(SHAPES))
    p.add_argument('--methods', nargs='+', choices=METHODS, default=['fla', 'combined'])
    p.add_argument('--scope', choices=['full', 'backward'], default='full',
                   help='Return outputs and gradients together, or time just the gradient computation')
    p.add_argument('--bt', type=int, default=16)
    p.add_argument('--warps', type=int, default=4)
    p.add_argument('--repeats', type=int, default=31)
    p.add_argument('--launches', type=int, default=4)
    p.add_argument('--seed', type=int, default=71)
    p.add_argument('--ir-dir', type=Path, help='Also save each generated saved-state pullback and its PTX')
    args = p.parse_args()
    if min(args.repeats, args.launches, args.bt, args.warps) < 1:
        p.error('repeats, launches, bt and warps must be positive')
    backward = args.scope == 'backward'
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / 'timings.csv').open('w', newline='') as timing, (args.output / 'summary.csv').open('w', newline='') as summary:
        raw, rec = csv.writer(timing, lineterminator='\n'), csv.writer(summary, lineterminator='\n')
        raw.writerow(['case', 'method', 'sample', 'us', 'scope', 'seed'])
        fields = [] if backward else ['q_err', 'k_err', 'qr_err', 'kr_err']
        rec.writerow(['case', 'shape', 'dtype', 'method', 'median_us', *fields, 'dq_err', 'dk_err',
                      'scope', 'seed', 'kernel', 'vtc_bt', 'vtc_warps'])
        for label in args.cases:
            shape, dtype = SHAPES[label]
            xs, seeds = make_inputs(shape, dtype, args.seed)
            original = [x.clone() for x in (*xs, *seeds)]
            truth = reference(xs, seeds)
            if backward:
                truth = truth[-2:]
            # Each call needs its own writable gradients and seed copies.
            methods = {m: [prepare(m, xs, seeds, args.bt, args.warps, backward) for _ in range(args.launches)]
                       for m in args.methods}
            samples, outputs = time_graphs(methods, args.repeats, args.seed, truth, dtype)
            for name, calls in outputs.items():
                errors = [max(es) for es in zip(*(check(values, truth, dtype) for values in calls))]
                times = samples[name]
                raw.writerows((label, name, i, t, args.scope, args.seed) for i, t in enumerate(times))
                kind = 'paired' if name.startswith('paired-') else ('row' if shape[-1] > 512 else 'block')
                tile = args.bt if shape[-1] <= 512 else 1
                config = (tile, args.warps) if name == 'combined' else ('', '')
                rec.writerow((label, 'x'.join(map(str, shape)), DTYPE[dtype], name, median(times), *errors,
                              args.scope, args.seed, kind, *config))
                print(label, name, args.scope, median(times), max(errors), flush=True)
                if args.ir_dir is not None and name.startswith('paired-ad'):
                    from kernels import saved_pullback
                    args.ir_dir.mkdir(parents=True, exist_ok=True)
                    kernel = saved_pullback(xs[0].numel() // shape[-1], shape[-1], DTYPE[dtype],
                                            args.bt, args.warps, name != 'paired-ad', name == 'paired-ad-fold')
                    for stage in ('ttgir', 'ptx'):
                        (args.ir_dir / f'{label}-{name}.{stage}').write_text(kernel.asm[stage])
            for value, initial in zip((*xs, *seeds), original):
                torch.testing.assert_close(value, initial, atol=0, rtol=0)
            timing.flush()
            summary.flush()

    if any(name.startswith('paired-ad') for name in args.methods):
        # Release the cached TTIR modules before Triton's Python bindings shut down.
        from kernels import saved_pullback
        saved_pullback.cache_clear()


if __name__ == '__main__':
    main()
