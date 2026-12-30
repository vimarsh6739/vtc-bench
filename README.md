# vtc-bench

Benchmarks for [VTC](https://github.com/EnzymeAD/vtc), which differentiates Triton programs.

[Workloads](benchmarks/README.md#workloads) · [Ablations](benchmarks/README.md#ablations) · [Compiler and regression checks](benchmarks/README.md#compiler-and-regression-checks) · [Reverse-mode tape requirements](benchmarks/README.md#reverse-mode-tape-requirements)

## Performance dashboard

[Benchmark dashboard](https://enzymead.github.io/vtc/benchmarks/) · [Latest PNG](https://enzymead.github.io/vtc/benchmarks/speedups.png) · [Timings as JSON](https://enzymead.github.io/vtc/benchmarks/state.json) · [Actions runs](https://github.com/EnzymeAD/vtc/actions/workflows/benchmarks.yml)

Each push to [VTC main](https://github.com/EnzymeAD/vtc) queues nine cases on a
Modal H100 using the latest benchmark checkout. See [runner setup](benchmarks/dashboard/#actions-runners)
for private repositories. [View speedups](https://enzymead.github.io/vtc/benchmarks/#speedups)
or [collect a quick or full run locally](benchmarks/dashboard/). Above 1×, VTC is faster.

## Flash Linear Attention

[FLA history](https://enzymead.github.io/vtc/benchmarks/#benchmark-fla) ·
[FLA speedups and PNG](https://enzymead.github.io/vtc/benchmarks/#suite=fla&scope=overview)

Initialize both [FLA implementations](benchmarks/fla/) with
`git submodule update --init --recursive -- fla-ref fla-vtc`.

After [setting up FLA](benchmarks/fla/#setup), run from the repository root.

```sh
python run-benchmark.py --list
python run-benchmark.py fla --op l2norm
```

## Liger Kernel

The [Liger suite](benchmarks/liger/) covers 32 single-kernel reverse
comparisons and five composite training calls. See the [timings and
remaining gaps](benchmarks/liger/performance.md) or check one pair first.

```sh
git submodule update --init -- liger-ref liger-vtc
python run-benchmark.py liger --coverage
python run-benchmark.py liger --op softmax --check-only
python run-benchmark.py liger --op softmax
```

## NeMo Speech

The [Speech suite](benchmarks/nemo/) covers ten training primals
and 58 paired configurations. Seven primals have direct single-kernel
backward comparisons. See the [compiler measurements](benchmarks/nemo/performance.md)
for the dev35 baseline and the dev38 compiler.

```sh
git submodule update --init -- nemo-ref nemo-vtc
python -m pip install -r benchmarks/nemo/requirements.txt
python run-benchmark.py nemo --list
python run-benchmark.py nemo --op rnnt-kl --check-only
python run-benchmark.py nemo --op rnnt-kl --phase both
```

## Single-kernel JVPs

The [forward-mode suite](benchmarks/jvp/) compares handwritten and
VTC-generated JVPs with independent FP64 checks. Start with one pair.

```sh
git submodule update --init -- reward-hacking-propensity-ref reward-hacking-propensity-vtc
python run-benchmark.py jvp --list
python run-benchmark.py jvp --op qgdn-pre --check-only
python run-benchmark.py jvp --op qgdn-pre
```

## EquiTriton

The [EquiTriton suite](benchmarks/equitriton/) compares 14 single-kernel
spherical harmonic VJPs and two controls. See the [kernel inventory and
numerical findings](benchmarks/equitriton/integration.md). The
[timing results](benchmarks/equitriton/performance.md) separate
the effects of launch geometry, autotuning and compiler changes.

```sh
git submodule update --init -- equitriton-ref equitriton-vtc
python -m pip install -r benchmarks/equitriton/requirements.txt
python run-benchmark.py equitriton --list
python run-benchmark.py equitriton --op direct-2 --check-only
python run-benchmark.py equitriton --op direct-2
```

## Generative Recommenders

The [kernel suite](benchmarks/generative-recommenders/) includes paired
Triton backward timings and separate multi-launch comparisons. See the
[inventory and limitations](benchmarks/generative-recommenders/TRACKING.md)
for the training contract of each primal.

```sh
git submodule update --init -- generative-recommenders-ref generative-recommenders-vtc
python run-benchmark.py generative-recommenders --list
python run-benchmark.py generative-recommenders --op jagged-reverse --check-only
python run-benchmark.py generative-recommenders --op jagged-reverse
```

## Mamba

The [Mamba suite](benchmarks/mamba/) pairs individual Triton primals
with upstream and generated reverse work. See the [kernel inventory](benchmarks/mamba/TRACKING.md)
and the [kernel timings](benchmarks/mamba/performance.md) for the
pure Triton subset, including the forward cost of saving intermediates.

```sh
git submodule update --init -- mamba-ref mamba-vtc
python -m pip install -r benchmarks/mamba/requirements.txt
python run-benchmark.py mamba --list
python run-benchmark.py mamba --op swiglu --check-only
```

## Artifact evaluation

Use a CUDA PyTorch environment with Triton 3.9. The [benchmark requirement](requirements.txt)
pins [VTC `0.1.0.dev42`](https://github.com/EnzymeAD/vtc/commit/3e402f6ac9f59481149d6f083aba7dbf9ac9038a)
and requires the matching [Triton-enabled Enzyme build](https://github.com/EnzymeAD/Enzyme-JAX/commit/06b0275d831b5fb484285ba7f2d47d1acd1078e2).
With both wheels in one directory, run
`python -m pip install --find-links /path/to/wheels -r requirements.txt`.

For an editable install, use a sibling VTC checkout at the pinned commit,
install the [build prerequisites](https://github.com/EnzymeAD/vtc/blob/3e402f6ac9f59481149d6f083aba7dbf9ac9038a/README.md#install)
and run from this repository's root.

```sh
mamba activate triton-dev
python ../vtc/scripts/install_enzyme.py
python -m pip install -r requirements.txt -e ../vtc
cd benchmarks
python saxpy/saxpy.py
python saxpy/saxpy.py --steps 3
python dflash_replay/dflash_replay.py
```

The [artifact guide](benchmarks/README.md) lists the workloads, dataset and model requirements, validation criteria, and commands for recording the evaluation environment. The suite was migrated from the [Triton AD benchmark tree at ba9d55b](https://github.com/vimarsh6739/triton/tree/ba9d55b13798ed69b9e305a2dcfa85942f8c012a/benchmarks).
