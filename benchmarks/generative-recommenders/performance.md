# Generative Recommenders on VTC dev38

For the latest split timings see the [eight split kernels](split-performance.md).
The earlier study below used the `afcf7cf` split implementations.

On a GeForce RTX 5090, the FP32 Helion split reverse fell from **116.098 to
1.312 µs** (88.49×). The [single-kernel table](#one-backward-kernel-per-side)
uses the same measurement boundary as the [current runner](README.md#measurement).

The full backward and step tables below document the earlier caller study.
They include gradient initialization, copies and conversions. In particular,
the large weighted LayerNorm graph gap includes work outside the reverse
kernel. Use the current runner to compare derivative kernels.

## Weighted LayerNorm without caller setup

For `weighted-layer-norm/large-n` (8,193 × 128), the [kernel timer](https://github.com/vimarsh6739/vtc-bench/commit/fab33233b5c114bd5e556066fa8cc431922d880b)
counts one generated reverse and both handwritten launches, including
the parameter reduction. The caller still initializes the gradients on
every replay. Fills, casts and launch gaps are outside these times.

| Type | Handwritten (µs) | VTC (µs) | VTC / hand |
|---|---:|---:|---:|
| FP32 | 6.112 | 5.856 | 0.958× |
| BF16 | 4.642 | 5.440 | 1.172× |
| FP16 | 4.480 | 5.440 | 1.214× |

The 1.697× FP32 [graph ratio](#full-backward) describes the whole
caller. The difference between metrics includes more than the `dX` fill.

**The FP32 ordering depends on the handwritten schedule.** We also ran
`--op weighted-layer-norm --config large-n` in two clean checkouts at
[the same revision](https://github.com/vimarsh6739/vtc-bench/commit/0fe35811c6fcbb3ea0de9c1817b9b02072a66a64)
with identical inputs and seeds. The first checkout reused the schedule
above. The second picked a different tile for
`_weighted_layer_norm_bwd_large_n`. The handwritten parameter reduction
kept its schedule. VTC used 32 rows and eight warps throughout.

| Handwritten rows per tile | Warps | Handwritten (µs) | VTC (µs) | VTC / hand |
|---:|---:|---:|---:|---:|
| 16 | 4 | 6.112 | 5.856 | 0.958× |
| 32 | 8 | 5.344 | 5.824–5.855 | 1.090–1.096× |

Each schedule has two reports. Upstream autotuning remained enabled.
Check the launch metadata before interpreting differences near parity.

We repeated the comparison on all 23 optimized configurations in three
precisions. The generated reverse beat the two handwritten launches in
all 15 jagged BMM cases and 16 of 18 weighted LayerNorm cases. All 36
one-to-one split comparisons favored the handwritten kernel at that pin.
The [packed row schedule](split-performance.md#results) brings the
geometric mean for those same 36 comparisons to 0.929× handwritten time.

Each case used one report on the same RTX 5090 with VTC dev38, seed 42
and three trials of 17 replays. The input and seed hashes, launch grids
and kernel binaries on each side matched the earlier study. Run the long
LayerNorm case first because the forward tuning key can cover several
row counts.

```sh
for dtype in float32 bfloat16 float16; do
  python run-benchmark.py generative-recommenders --op weighted-layer-norm \
    --config large-n --config default --config swish --config traceable \
    --config weight-only --config padded --dtype "$dtype" \
    --output "results/generative-recommenders/norm-$dtype.json"
  python run-benchmark.py generative-recommenders --op helion-split --op split \
    --op split-prefix --op split-multi --op split-prefix-multi --op jagged-bmm \
    --config all --dtype "$dtype" --output "results/generative-recommenders/splits-bmm-$dtype.json"
done
```

## Earlier caller study

We measured the [changes in the VTC fork](https://github.com/vimarsh6739/generative-recommenders/compare/d7861a5...afcf7cf)
on 23 configurations of seven primals in three precisions. Both VTC
revisions use dev38 with the NeMo compiler optimizations. Each optimized
backward calls one VTC-generated reverse kernel. The handwritten reference
stayed frozen throughout.

Times are in microseconds. **Speedup** is original VTC time divided by
final VTC time. **VTC / hand** is final VTC time divided by handwritten
time. Ratios below one in this last column favor VTC. The intermediate
revision changed reverse tiling, kept narrow BMM inputs with FP32
gradients and reused split cotangents. The final revision added smaller
16-bit split tiles and grouped short fills and conversions.

## One backward kernel per side

| Case | Type | Before | Intermediate | Final | Handwritten | Speedup | VTC / hand |
|---|---|---:|---:|---:|---:|---:|---:|
| `helion-split/default` | FP32 | 116.10 | 1.31 | 1.31 | 1.09 | 88.49× | 1.206× |
| `helion-split/default` | BF16 | 21.18 | 2.11 | 1.60 | 1.09 | 13.24× | 1.471× |
| `helion-split/default` | FP16 | 21.15 | 2.11 | 1.60 | 1.09 | 13.22× | 1.471× |
| `helion-split/skip-left` | FP32 | 17.63 | 1.28 | 1.28 | 1.18 | 13.78× | 1.081× |
| `split/default` | FP32 | 1.22 | 1.28 | 1.28 | 1.09 | 0.95× | 1.176× |
| `split/default` | BF16 | 1.66 | 1.66 | 1.66 | 1.09 | 1.00× | 1.529× |
| `split-prefix-multi/default` | BF16 | 2.11 | 3.14 | 1.66 | 1.02 | 1.27× | 1.625× |

Across the 36 isolated comparisons the geometric mean speedup was 1.82×.
Nineteen improved, six tied and eleven slowed down at the recorded
precision. All 36 still trailed handwritten, with a geometric mean ratio
of 1.37×. The largest increase was 0.096 µs for FP32 `split-prefix/default`
(1.184 → 1.280 µs). Its new row masks also removed copies outside the
kernel, which improved the full backward.

The intermediate BF16 `split-prefix-multi` kernel regressed from 2.11
to 3.14 µs. The final revision caps short 16-bit multirow splits at
128 elements per program where the feature width allows it. That brought
the kernel down to 1.66 µs.

## Full backward

| Case | Type | Before | Intermediate | Final | Handwritten | Speedup | VTC / hand |
|---|---|---:|---:|---:|---:|---:|---:|
| `helion-split/default` | FP32 | 118.50 | 2.08 | 2.08 | 1.09 | 56.97× | 1.912× |
| `helion-split/default` | BF16 | 24.23 | 2.85 | 2.31 | 1.09 | 10.51× | 2.119× |
| `split/default` | FP32 | 3.58 | 2.05 | 2.05 | 1.09 | 1.75× | 1.882× |
| `split/default` | BF16 | 4.70 | 2.37 | 2.40 | 1.09 | 1.96× | 2.206× |
| `split-prefix-multi/default` | BF16 | 5.18 | 3.84 | 2.40 | 1.02 | 2.16× | 2.343× |
| `weighted-layer-norm/large-n` | FP32 | 43.23 | 13.63 | 10.75 | 6.34 | 4.02× | 1.697× |
| `weighted-layer-norm/large-n` | BF16 | 22.24 | 12.54 | 9.66 | 4.86 | 2.30× | 1.987× |
| `weighted-layer-norm/large-n` | FP16 | 146.53 | 12.54 | 9.66 | 4.67 | 15.16× | 2.068× |
| `jagged-bmm/default` | FP32 | 32.83 | 5.25 | 4.19 | 10.50 | 7.83× | 0.399× |
| `jagged-bmm/default` | BF16 | 41.47 | 8.10 | 5.73 | 6.37 | 7.24× | 0.899× |
| `jagged-bmm/default` | FP16 | 41.51 | 8.10 | 5.73 | 6.30 | 7.25× | 0.909× |
| `jagged-bmm/transposed` | FP32 | 26.79 | 4.99 | 3.94 | 8.16 | 6.81× | 0.482× |
| `jagged-bmm/transposed` | BF16 | 35.52 | 8.03 | 5.63 | 6.40 | 6.31× | 0.880× |
| `jagged-bmm/split-k` | FP32 | 30.02 | 17.50 | 17.50 | 4,559.14 | 1.71× | 0.004× |

Jagged BMM and weighted LayerNorm each use two handwritten launches.
Their comparison includes all GPU work. Only the BF16 and FP16
elementwise bias cases still trail handwritten BMM. The default BMM has
lengths
`[73, 0, 131, 17]`, K = 35 and N = 47. The `split-k` case explicitly
requests the upstream split-K path on one 32,771-row sequence with
K = N = 32. Its unusually slow FP32 reference predates these changes.
The VTC improvement on that case was 1.71×. Excluding all three
`split-k` points changes the geometric mean of VTC / hand over backward
graphs from 1.33× to 1.55×.

The `large-n` case exercises the explicit large-row API at 8,193 × 128.
A separate public `triton_layer_norm` run used the same VTC launch and
measured 43.26 → 10.75 µs in FP32. The old reverse inherits the
forward autotuner's row count. This run used four rows in FP32, eight
in BF16 and one in FP16. The new reverse uses 32 for all three.
An [earlier dev38 run](https://github.com/vimarsh6739/vtc-bench/commit/1ffcf5b29717386d022c1000a114ba8f93370945)
on a different 5090 used two rows for the same FP32 input and measured
65.49 µs. We excluded those reports from the matched results.

## Forward and backward

| Case | Type | Before | Intermediate | Final | Handwritten | Speedup | VTC / hand |
|---|---|---:|---:|---:|---:|---:|---:|
| `helion-split/default` | FP32 | 521.60 | 442.72 | 432.64 | 190.11 | 1.21× | 2.276× |
| `helion-split/default` | BF16 | 500.03 | 414.14 | 452.06 | 203.49 | 1.11× | 2.222× |
| `weighted-layer-norm/large-n` | FP32 | 46.34 | 16.64 | 13.70 | 9.25 | 3.38× | 1.481× |
| `weighted-layer-norm/large-n` | BF16 | 24.38 | 14.66 | 14.66 | 6.91 | 1.66× | 2.120× |
| `jagged-bmm/default` | FP32 | 35.94 | 8.83 | 7.74 | 14.21 | 4.64× | 0.545× |
| `jagged-bmm/default` | BF16 | 43.65 | 10.27 | 8.35 | 8.86 | 5.23× | 0.942× |

## All measured configurations

| Scope | Cases per type | FP32 speedup | FP32 VTC / hand | BF16 speedup | BF16 VTC / hand | FP16 speedup | FP16 VTC / hand |
|---|---:|---:|---:|---:|---:|---:|---:|
| Single kernel | 12 | 1.75× | 1.13× | 2.01× | 1.50× | 1.71× | 1.49× |
| Backward graph | 23 | 2.76× | 1.02× | 2.69× | 1.52× | 2.93× | 1.51× |
| Forward + backward graph | 21 | 1.82× | 0.89× | 2.07× | 1.24× | 2.25× | 1.21× |
| Eager Helion step | 2 | 1.13× | 2.16× | 1.12× | 2.13× | 1.10× | 2.11× |

The table gives each configuration equal weight within a scope and dtype.
The geometric mean speedup over all 69 backward graphs was 2.79×. For
every graph, the slowest of three final report medians beat the fastest
original report median. All 69 step medians improved too, with one report
per revision. The eager Helion step includes host work. Its FP32 speedup
was 1.21× even though the isolated kernel sped up 88.49×. These timings
describe individual operators. Model throughput depends on the workload.

## Why the times changed

| VTC reverse | Type | Programs | Local bytes per thread | Local sectors | Global atomic and reduction sectors |
|---|---|---:|---:|---:|---:|
| `helion-split/default` | FP32 | 18 → 558 | 4,120 → 0 | 814,977 → 0 | 4,048 |
| `helion-split/default` | BF16 | 12 → 1,116 | 384 → 0 | 209,664 → 0 | 7,526 → 7,530 |
| `weighted-layer-norm/large-n` | FP32 | 2,049 → 257 | 0 | 0 | 131,136 → 16,448 |
| `weighted-layer-norm/large-n` | BF16 | 1,025 → 257 | 0 | 0 | 65,600 → 16,448 |
| `jagged-bmm/default` | FP32 | 12 → 108 | 2,072 → 0 | 129,216 → 0 | 2,992 → 8,921 |
| `jagged-bmm/default` | BF16 | 12 → 108 | 2,072 → 0 | 129,216 → 0 | 2,992 → 8,921 |
| `jagged-bmm/transposed` | FP32 | 12 → 108 | 2,360 → 0 | 175,440 → 0 | 3,122 → 8,787 |
| `split/default` | FP32 | 1,116 | 0 | 0 | 4,048 |
| `split/default` | BF16 | 1,116 | 0 | 0 | 7,528 → 7,526 |

Arrows show original and final values. A single value means both were
equal. Separate Nsight Compute profiles matched timed launches by input,
grid and cubin. Local sectors sum loads and stores. The last column
sums global atomics and reductions. Sectors are 32 bytes.

* **Splits.** On the 368 × 67 Helion input, reducing work per program
  eliminated local traffic and exposed parallel work. Masked accesses
  or an early return let VTC borrow the output cotangents. In a separate
  FP32 test with 64 sequences of 1,024 rows and width 128, the eager
  backward allocation peak above live inputs and seeds dropped from
  64 MiB to 32 MiB, plus 1 KiB in both runs. That includes the 32 MiB
  returned gradient. Each of three trials gave these values for Helion,
  single-row and multirow splits.
* **Jagged BMM.** Smaller tiles eliminated spills even as global
  reductions increased. For BF16 the two reverse dots keep narrow
  operands and FP32 accumulation. Nsight counted 1,152 tensor pipe
  instructions in the default BF16 reverse, up from zero. The number of
  GPU events in that backward fell from ten to seven to three. The
  intermediate and final BMM kernel instruction bytes and grids matched
  for the default and transposed cases in all three precisions.
* **Weighted LayerNorm.** Larger tiles reduce the number of updates to
  the shared FP64 parameter gradients. Grouping the affine pair's fills
  and conversions removed three more GPU events. The final FP32 trace
  spent 5.89 µs in the generated kernel. The remaining time includes
  casts, initialization and gaps between those launches.

## Remaining compiler opportunities

* The [updated split schedule](split-performance.md#what-changed-in-the-primal)
  now exposes disjoint writes in all 63 measured cases. The earlier
  opportunity remains for indirect offsets and masks. Proving disjoint
  writes there could replace atomic additions with direct stores.
  Gradient initialization stays with the caller. The `skip-left` case
  needs zeros in the skipped region.
  Preserve aliased and strided seeds. See the
  [branch and mask reproducer](repros/split_seeds.py).
* Let affine inputs keep their storage precision with FP64 gradients.
  Dev38 supports FP16 or BF16 inputs with FP32 gradients. A wider option
  could remove affine input conversions while preserving reduction
  accuracy. The [bias reproducer](repros/bmm_bias.py) also shows why
  narrowing a broadcast gradient before the reduction can lose a unit
  contribution under cancellation.

See the [tracker](TRACKING.md#optimized-callers-on-dev38) for the upstream
and mixed-precision tests and the [FP32 validation](VALIDATION-dev38.md)
for every primal. The timing sample covers this GPU and the selected
shapes. Recheck the schedules on other architectures.

## Measurement protocol

The [baseline runner](https://github.com/vimarsh6739/vtc-bench/commit/0e75a2b929f76e06ace9e1db6a2cea9b90cfde69)
pins [the original VTC port](https://github.com/vimarsh6739/generative-recommenders/commit/d7861a5757095f614c7d27182f7959d2bf1454e3).
The [updated runner](https://github.com/vimarsh6739/vtc-bench/commit/78731bfdc78799a519d45ebbd1f4a3b72aea813a)
pins [the optimized port](https://github.com/vimarsh6739/generative-recommenders/commit/afcf7cfced7b6bf1a2935b09d855e0f80f0d171e).
The [intermediate runner](https://github.com/vimarsh6739/vtc-bench/commit/281005ccf14cf8bc82987f077d1aa3f608e32b91)
pins [the first five changes](https://github.com/vimarsh6739/generative-recommenders/commit/99817377c5101d0d4c52914694613d540a88b79f).
All three use the same [handwritten revision](https://github.com/meta-recsys/generative-recommenders/commit/8f2707d403571aec909c347ebe8abce4f596eb98)
and the same [VTC dev38](https://github.com/EnzymeAD/vtc/commit/63577cc67a7226302efb44e7ead15c5ba1355f87)
and [Enzyme wheel build](https://github.com/EnzymeAD/Enzyme-JAX/commit/906afc7f36e85f09b6d308b59cc4c7dc35cfbea2).
The [validation report](VALIDATION-dev38.md) gives the rest of the stack.
These measurements isolate caller changes with the NeMo compiler optimizations
already enabled. The input generator, correctness limits and timers are unchanged.

We used GPU 1 on a shared host. Sampling the compute process list about
once a second detected no other compute process on that GPU. Shorter
bursts can escape sampling. All 174 comparisons matched the handwritten
binaries and schedules. The VTC schedules were stable within each revision.
VTC forward function bytes or grids changed in 61 of 69 step cases.
These steps include the effects of primal refactors and autotuner choices.

The runner executes the reference and VTC in separate processes. Each trial
warms up five times and takes the median of 17 replays. Each report takes
the median of three trials. Backward results take the median of three
reports per revision. We alternated which revision went first over the
three rounds. The intermediate timings came from three earlier backward
rounds and one step report on the same GPU. Step timings use one report
per revision. Timings exclude compilation, autotuning, the FP64 oracle
and correctness checks. CUDA graph spans include initialization,
conversions, copies and reduction work.
The isolated kernel uses the matching profiler event. The Helion forward
reads two offsets on the host, so only its step uses eager CUDA events.

## Reproduce

Use a clean private clone with [the pinned environment](README.md#setup).
Keep results and the Triton cache outside the checkout. This Bash example
switches the clone between the measured revisions. Set the GPU index and
assembler path for the local host.

```bash
set -e
gr_results=$(mktemp -d)
export TRITON_CACHE_DIR="$(mktemp -d)" TRITON_CACHE_AUTOTUNING=1
export CUDA_VISIBLE_DEVICES=1 TRITON_PTXAS_PATH=/usr/local/cuda-12.9/bin/ptxas
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export XLA_PYTHON_CLIENT_PREALLOCATE=false
gr=(python run-benchmark.py generative-recommenders)
gr_ops=(--op helion-split --op jagged-bmm --op weighted-layer-norm
        --op split --op split-prefix --op split-multi --op split-prefix-multi)

gr_checkout() {
  case "$1" in
    before) git switch --detach 0e75a2b929f76e06ace9e1db6a2cea9b90cfde69 ;;
    after)  git switch --detach 78731bfdc78799a519d45ebbd1f4a3b72aea813a ;;
    *) return 1 ;;
  esac
  git submodule update --init -- generative-recommenders-ref generative-recommenders-vtc
  test -z "$(git status --porcelain)"
}
gr_checkout after
"${gr[@]}" --list
for dtype in bfloat16 float16 float32; do
  "${gr[@]}" "${gr_ops[@]}" --config all --dtype "$dtype" --seed 42 --check-replays \
    --output "$gr_results/check-$dtype-42.json"
  "${gr[@]}" "${gr_ops[@]}" --config all --dtype "$dtype" --seed 137 --check-only \
    --output "$gr_results/check-$dtype-137.json"
done
"${gr[@]}" --op all --config all --check-replays --output "$gr_results/suite.json"
python benchmarks/generative-recommenders/summarize.py --require-suite "$gr_results/suite.json"
```

For a quick measurement run `python run-benchmark.py generative-recommenders --op helion-split`.
Continue with the following commands to reproduce the grouped comparison.
The long normalization case runs first in a fresh process. Triton's forward
cache key can cover multiple row counts. Warm the old BMM choices with a
separate correctness run. Two attempts with a cold cache hit incomplete
CUPTI captures between cases. The runner rejected both. All recorded
timings require the full launch pattern for each of the 17 replays.

```bash
gr_round() {
  local revision=$1 trial=$2 mode=backward dtype prefix
  gr_checkout "$revision"
  mkdir -p "$gr_results/$revision"
  if [[ $trial = step ]]; then mode=step; fi
  for dtype in float32 bfloat16 float16; do
    prefix="$gr_results/$revision/$trial-$dtype"
    "${gr[@]}" --dtype "$dtype" --mode "$mode" --op helion-split --config all \
      --output "$prefix-helion.json"
    "${gr[@]}" --dtype "$dtype" --mode "$mode" --op split --op split-prefix \
      --op split-multi --op split-prefix-multi --config all --output "$prefix-splits.json"
    "${gr[@]}" --dtype "$dtype" --mode "$mode" --op weighted-layer-norm \
      --config large-n --config default --config swish --config traceable \
      --config weight-only --config padded --output "$prefix-norm.json"
    "${gr[@]}" --dtype "$dtype" --mode "$mode" --op jagged-bmm --config all \
      --output "$prefix-bmm.json"
  done
}
gr_round after 1
gr_checkout before
for dtype in float32 bfloat16 float16; do
  "${gr[@]}" --op jagged-bmm --config all --dtype "$dtype" --check-replays \
    --output "$gr_results/warm-$dtype.json"
done
gr_round before 1
gr_round before 2
gr_round after 2
gr_round after 3
gr_round after step
gr_round before 3
gr_round before step
gr_checkout after
python benchmarks/generative-recommenders/compare.py --before "$gr_results"/before/*.json \
  --after "$gr_results"/after/*.json > "$gr_results/comparison.csv"
echo "$gr_results"
```
