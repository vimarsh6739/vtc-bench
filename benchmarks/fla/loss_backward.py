"""Time one named CUDA backward kernel per checkout on a fixed loss input."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from importlib.metadata import version
import json
import multiprocessing
import os
from pathlib import Path
import shutil
from statistics import median
import subprocess
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]


def vtc_version():
    # A checkout on PYTHONPATH can shadow an older installed distribution.
    import vtc

    source = Path(vtc.__file__).resolve().parents[1]
    if (source / ".git").exists() and shutil.which("git"):
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source, text=True).strip()
    return version("vtc")


def fingerprint(values):
    import torch

    digest = hashlib.sha256()
    for value in values:
        digest.update(value.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return digest.hexdigest()


def workload(torch, name, combined):
    if name == "ce":
        from fla.modules.fused_cross_entropy.ops import cross_entropy_bwd, cross_entropy_fwd

        torch.manual_seed(42)
        n, v = 1024, 16384
        x = torch.randn(n, v, dtype=torch.bfloat16, device="cuda")
        ids = torch.randint(v, (n,), device="cuda")
        ids[::7] = -100
        seed = torch.full((n,), 1 / (n - (n + 6) // 7), device="cuda")
        _, _, lse, _, _ = cross_entropy_fwd(x, ids)

        def backward():
            return cross_entropy_bwd(x, ids, None if combined else lse, seed, total_classes=v)

        return [x, ids, seed], lse, backward

    from fla.modules.grpo.ops import fused_grpo_loss

    torch.manual_seed(91)
    b, t, v = 4, 256, 8192
    x = torch.randn(b, t + 1, v, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    ids = torch.randint(v, (b, t + 1), device="cuda")
    advantage = torch.randn(b, device="cuda")
    chosen = x.detach()[:, :-1].float().log_softmax(-1).gather(-1, ids[:, 1:, None]).squeeze(-1)
    ref = chosen + 0.1 * torch.randn(b, t, device="cuda")
    seed = torch.randn(b, t, device="cuda")
    loss = fused_grpo_loss(x, ref, ids, advantage, beta=0.1, save_kl=False, inplace=False)

    def backward():
        return torch.autograd.grad(loss, x, seed, retain_graph=True)[0]

    # FLA saves the row LSE. VTC saves the selected log probability.
    return [x, ids, advantage, ref, seed], loss.grad_fn.saved_tensors[0], backward


def check_gradient(torch, name, values, grad):
    x, ids, *extra, seed = [a.detach().cpu() for a in values]
    x = x.double().requires_grad_()
    if name == "ce":
        loss = torch.nn.functional.cross_entropy(x, ids, reduction="none")
    else:
        advantage, ref = extra
        logp = x[:, :-1].log_softmax(-1).gather(-1, ids[:, 1:, None]).squeeze(-1)
        diff = ref.double() - logp
        loss = -(logp - logp.detach()).exp() * advantage.double()[:, None] + 0.1 * (diff.expm1() - diff)
    expected, = torch.autograd.grad(loss, x, seed.double())
    error = grad.detach().cpu().double() - expected
    l2 = float(error.norm() / expected.norm())
    linf = float(error.abs().max() / expected.abs().max())
    if grad.shape != expected.shape or not (l2 < 0.006 and linf < 0.01):
        raise AssertionError(f"FP64 gradient check failed for {name} with relative L2 {l2} and Linf {linf}")
    return dict(relative_l2=l2, relative_linf=linf)


def measure(torch, graph, kernel):
    from torch.profiler import ProfilerActivity, profile

    runs = []
    for _ in range(3):
        for _ in range(5):
            graph.replay()
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as p:
            for _ in range(59):
                graph.replay()
            torch.cuda.synchronize()
        samples = sorted((e for e in p.events() if e.device_type == torch.autograd.DeviceType.CUDA and e.name == kernel),
                         key=lambda e: e.time_range.start)
        if len(samples) != 59:
            raise RuntimeError(f"Expected one {kernel} per replay, got {len(samples)} events for 59 replays")
        runs.append(median(e.time_range.elapsed_us() for e in samples[21:-21]))
    return runs


def cached_times(cached, signature):
    # Tuning can alternate between two schedules on successive runs. Retain
    # the measurements for each binary, even after a different one wins.
    entries = list(cached.get("history", ()))
    if cached.get("runs_us"):
        entries.append(dict(signature=cached["signature"], runs_us=cached["runs_us"]))
    hits = [entry["runs_us"] for entry in entries if entry["signature"] == signature]
    return (hits[-1] if hits else None), [entry for entry in entries if entry["signature"] != signature]


def run(checkout, name, cached, check_only, combined, *, check_ref=False):
    os.environ.update(FLA_DISABLE_BACKEND_DISPATCH="1", FLA_CACHE_MODE="disabled", FLA_CACHE_RESULTS="0")
    sys.path.insert(0, str(ROOT / checkout))
    sys.path.append(str(ROOT / "benchmarks"))
    import torch
    import fla
    from triton.runtime.jit import JITFunction
    from ttir_study.cross_compile import kernel_code_hash

    if Path(fla.__file__).resolve().parent != ROOT / checkout / "fla":
        raise RuntimeError(f"Wrong FLA checkout {fla.__file__}")
    vtc = checkout == "fla-vtc"
    stem = "cross_entropy" if name == "ce" else "grpo"
    kernel = f"revdiffe{stem}_fwd_kernel" if vtc else f"{stem}_bwd_kernel"
    torch.set_num_threads(min(torch.get_num_threads(), 8))
    with torch.cuda.stream(torch.cuda.Stream()):
        values, saved, backward = workload(torch, name, vtc and combined)
        # Check state within this implementation. The two checkouts can
        # retain different quantities or round their forward passes differently.
        saved_digest = fingerprint([saved])
        inputs = fingerprint(values)
        backward()  # Finish compilation and autotuning before inspecting the final launch.
        calls = []
        launch = JITFunction.run

        def record(*args, **kwargs):
            compiled = launch(*args, **kwargs)
            if getattr(compiled, "name", None) == kernel:
                calls.append((compiled, list(kwargs["grid"])))
            return compiled

        with patch.object(JITFunction, "run", record):
            grad = backward()
        if len(calls) != 1:
            raise RuntimeError(f"Expected one warmed {kernel} launch, got {len(calls)}")
        compiled, grid = calls[0]
        meta = compiled.metadata
        # Hash the whole image when the LLVM section reader is unavailable.
        binary = compiled.asm["cubin"]
        code = kernel_code_hash(binary) if shutil.which("llvm-readobj") else hashlib.sha256(binary).hexdigest()
        signature = dict(
            kernel=kernel, grid=grid, inputs=inputs, code=code, saved=saved_digest,
            device=str(torch.cuda.get_device_properties(0).uuid), warps=meta.num_warps, stages=meta.num_stages,
            shared=meta.shared, registers=compiled.n_regs, spills=compiled.n_spills,
            scratch=getattr(meta, "global_scratch_size", 0), torch=str(torch.__version__), triton=version("triton"),
        )
        row = dict(signature=signature, reductions=compiled.asm["ttir"].count('"tt.reduce"'))
        if vtc or check_ref:
            row.update(check_gradient(torch, name, values, grad))
        if vtc:
            row.update(compiler=version("enzyme-ad"), vtc=vtc_version())
        if fingerprint(values) != inputs or fingerprint([saved]) != saved_digest:
            raise AssertionError("The backward mutated its inputs, seed or saved tensor")
        if not check_only:
            timings, row["history"] = cached_times(cached, signature)
            if timings:
                row.update(runs_us=timings, reused=True)
            else:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                    captured = backward()
                for _ in range(12):
                    graph.replay()
                torch.cuda.synchronize()
                row.update(runs_us=measure(torch, graph, kernel), reused=False)
                if vtc or check_ref:
                    check_gradient(torch, name, values, captured)
                if fingerprint(values) != inputs or fingerprint([saved]) != saved_digest:
                    raise AssertionError("Graph replay mutated its inputs, seed or saved tensor")
        return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("loss", choices=("ce", "grpo"))
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--combined", action="store_true", help="Withhold the saved LSE from the local CE replay")
    parser.add_argument("--retime", action="store_true", help="Ignore matching measurements in the results file")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.combined and args.loss != "ce":
        parser.error("--combined is for CE only. GRPO always uses combined reverse.")
    path = args.output or ROOT / "results" / f"{args.loss}-backward.json"
    cached = {} if args.check_only or args.retime or not path.exists() else json.loads(path.read_text())
    results = {}
    for checkout in ("fla-ref", "fla-vtc"):
        with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as worker:
            job = worker.submit(run, checkout, args.loss, cached.get(checkout, {}), args.check_only, args.combined)
            results[checkout] = job.result()
    hand, ad = results.values()
    for key in ("inputs", "device", "torch", "triton"):
        if hand["signature"][key] != ad["signature"][key]:
            raise AssertionError(f"Unmatched {key}")
    print(f"{args.loss} VTC vs FP64 relative L2 {ad['relative_l2']:.4%}, Linf {ad['relative_linf']:.4%}")
    print(f"VTC backward TTIR reductions {ad['reductions']}")
    if not args.check_only:
        for arm, row in results.items():
            warps = row["signature"]["warps"]
            print(f"{arm} {median(row['runs_us']):.3f} us, {warps} warps" + (" (cached)" if row["reused"] else ""))
        ratio = median(ad["runs_us"]) / median(hand["runs_us"])
        print(f"AD / FLA {ratio:.3f}x")
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(json.dumps(dict(results, ad_over_fla=ratio), indent=2) + "\n")


if __name__ == "__main__":
    main()
