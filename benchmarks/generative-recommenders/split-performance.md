# Generative Recommenders split results on VTC dev38

**Backward took 0.904× handwritten time, down from 1.656×.**
All 63 cases improved over the earlier VTC revision. The largest gain was
`split-lb/skip-left` in BF16 and FP16, from **17.440 to 0.992 µs** per
generated reverse. The handwritten kernel took 1.280 µs in both precisions.

The [eight changes in the library](https://github.com/vimarsh6739/generative-recommenders/compare/afcf7cfced7b6bf1a2935b09d855e0f80f0d171e...efa178f2eef1c79ea1c519f87f8e6425ebf5b4ee)
change how the primal assigns work to programs. VTC still differentiates
each named Triton entry point with combined reverse and `fast_math=True`.
There are no compiler changes, handwritten derivatives, new saved tensors
or changes to the timer.

## Results

Each case pairs **one generated reverse with one handwritten kernel**.
The suite has eight split definitions, 21 configurations and three dtypes.
Ratios are unweighted geometric means over configuration and dtype pairs.
Each revision uses its own matched reference measurements. Speedup divides
old VTC time by new VTC time. The last three columns count new VTC times
relative to handwritten using a ±1% band for descriptive grouping.

| Backward | Cases | Old / hand | New / hand | Speedup | Faster | Within 1% | Slower |
|---|---:|---:|---:|---:|---:|---:|---:|
| FP32 | 21 | 1.150× | 0.886× | 1.30× | 18 | 2 | 1 |
| BF16 | 21 | 2.054× | 0.915× | 2.24× | 17 | 1 | 3 |
| FP16 | 21 | 1.922× | 0.911× | 2.10× | 17 | 1 | 3 |
| **All** | **63** | **1.656×** | **0.904×** | **1.83×** | **52** | **4** | **7** |

For just the [five splits in the earlier study](performance.md#one-backward-kernel-per-side),
the 36 matched backward comparisons went from 1.369× to 0.929× handwritten
time. Of these, 30 were faster by over 1%, one was within 1%, and five were
slower by over 1%. Several definitions share the same row lookup. The cases
measure library coverage and do not represent a production workload mix.

**Default BF16 backward times** are in microseconds. The handwritten
column is the reference paired with the updated implementation.

| Operator | Handwritten | Old VTC | New VTC | Speedup |
|---|---:|---:|---:|---:|
| `split` | 1.088 | 1.664 | 1.024 | 1.625× |
| `split-prefix` | 1.087 | 1.696 | 1.024 | 1.656× |
| `split-multi` | 1.056 | 1.664 | 1.024 | 1.625× |
| `split-prefix-multi` | 1.056 | 1.696 | 1.024 | 1.656× |
| `helion-split` | 1.088 | 1.600 | 1.024 | 1.563× |
| `tensor-split` | 1.088 | 1.696 | 1.024 | 1.656× |
| `tensor-split-multi` | 1.152 | 4.064 | 1.024 | 3.969× |
| `split-lb` | 1.280 | 17.121 | 0.992 | 17.259× |

**Forward plus backward** was measured separately. Each step counts one
forward kernel and one reverse kernel. Over the same 63 cases the ratio
went from 1.360× to 0.717× handwritten time. All 63 updated steps were
faster than handwritten. The updated step ratios were 0.673× in FP32,
0.740× in BF16 and 0.741× in FP16. Helion reads offsets on the host in
forward, so its step uses eager device events. The host reads are outside
the reported kernel time.

## Why the old reverse was slow

A split copies a row to one of two outputs. In backward the input row
receives the seed from that destination. The old sequence grid used
`oa[batch] + ob[batch] + position` to address the input. Correct offsets
guarantee disjoint rows, but the addresses depend on runtime loads.
The load-balanced variant started from output rows and searched for the
input row. In both layouts dev38 emitted atomic adds to `dX`. Knowing
that `dX` starts at zero does not establish that two programs cannot
write to the same address.

We checked the binaries against the cubin hashes in the timing reports.
All 63 old reverse launches used atomics. Of these, 40 were width-67 BF16
or FP16 cases. Their scalar additions lowered to 32-bit compare-and-swap
loops (`ATOMG.E.CAS`). Adjacent half values share a word and can cause
retries even when each element has just one writer. The other 23 kernels
used native atomic reductions. All 63 new reverse launches used ordinary
stores without atomics.

In `split-lb/default` the old 16-row, two-warp BF16 program had 2,048 tile
positions across 64 lanes. The compiled code had 32 scalar compare-and-swap
sites per side, 80 registers per thread and spills. Only 24 programs ran.
On the new input grid, 368 one-warp programs each handle one row, use
16 registers and have no spills. The long `tile-search` case retains a
multirow tile and searches combined batch boundaries.

### Separating atomics from tile size

The [diagnostic](repros/split_ownership.py) runs the actual generated
`split-lb` reverse. The packed input cases compare two zeroed `dX` buffers
with identical shape, strides and alignment. One is a contiguous prefix
of a larger allocation. That view disables the full-storage condition for
a direct store in dev38. The other owns its entire allocation. Every
gradient is checked against FP64 autograd.

| Layout | Rows | Warps | Update | BF16 (µs) | FP32 (µs) |
|---|---:|---:|---|---:|---:|
| Output | 16 | 2 | Atomic | 17.376 | 1.760 |
| Input, view | 16 | 2 | Atomic | 17.376 | 1.568 |
| Input, full | 16 | 2 | Store | 1.568 | 1.376 |
| Input, view | 1 | 4 | Atomic | 1.536 | 1.025 |
| Input, full | 1 | 4 | Store | 1.024 | 1.024 |
| Input, view | 1 | 1 | Atomic | 2.528 | 1.024 |
| Input, full | 1 | 1 | Store | 1.024 | 1.024 |

At fixed input indexing and a fixed 16-row tile, enabling direct stores
cut BF16 time by 11.1×. Reducing the tile then cut another 0.544 µs. With
one row per program, native FP32 atomics and stores measured the same to
within 0.001 µs. FP32 benefited mainly from the work distribution.

## What changed in the primal

Each program loads a contiguous input row or tile and writes to two
disjoint, masked output ranges. In the default legacy case this reduces
1,116 padded row slots to 368 real rows. The [row mapping and bounds](TRACKING.md#split-kernel-scheduling)
explain how a reduction over the offsets recovers the output side and
index without an inverse map. Multirow forwards retain their autotuners.
The generated reverses size the tiles using row count and feature width.
A skipped output is passive. Keeping each destination separate also
lets VTC borrow disjoint seeds on the tensor API.

For the [large single-row tensor split](TRACKING.md#jagged-tensor-api),
peak FP32 allocation fell from 40.63 to 24.90 GiB on the same validation
allocator. The new call also fit in native GPU memory. Both checked all
2,181,410,816 output elements and input gradients exactly. Managed memory
was used only for correctness and peak allocation checks.

### Remaining gaps

All seven backward losses above 1% were dense-left configurations with
217 input rows and 67 columns. The largest was `split/dense` in BF16
and FP16 at 0.992 µs versus 0.928 µs. The others trailed by 0.031–0.032 µs.
Even with a dense left side, each program still needs the right offsets
to route its row. Varying the launch from one to two or four warps gave
no consistent improvement across the 12 dense cases. The gaps span
one or two of the roughly 0.032 µs increments seen in these timings.

The absence of atomics applies to the measured suite. The bounded scan
does not cover every supported shape. The library retains alternative
grids for short FP32 inputs, large batches, overflow protection and
certain padded inputs. Those paths can still issue atomic adds.

## Reproduction

We compared [the earlier benchmark](https://github.com/vimarsh6739/vtc-bench/commit/0b13caa8004a9e3ce72486428bcf9b641cd0351e)
with [the packed split benchmark](https://github.com/vimarsh6739/vtc-bench/commit/5c17cf6e36e2478d0619f8b7170f585b56d113e5).
Both pin the [same reference](https://github.com/meta-recsys/generative-recommenders/commit/8f2707d403571aec909c347ebe8abce4f596eb98).
The new fork pin is `efa178f` and the earlier pin is `afcf7cf`. The host
had a GeForce RTX 5090, driver 575.57.08 and CUDA 12.9. Use the
[dev38 environment](README.md#reproducing-the-validation-environment)
and [setup instructions](README.md#setup). The two checkouts run in
separate processes on the same idle GPU.

The [kernel timer](README.md#measurement) excludes compilation, tuning,
caller fills, seed copies, conversions and launch gaps. Each replay still
initializes the required gradients. Each report uses three trials of 17
measured replays after warmup. We used the median of three independent
reports per revision for backward and one report per revision for steps.
All matched reference launches kept identical binaries and schedules.
Generated schedules were stable across reports within each revision.

A separate check from a fresh clone of `5c17cf6` passed all 63 cases
and measured **0.907×** handwritten time for backward. The reference
autotuner picked different reverse launch settings in 20 multirow
cases versus the last main report. The 63 generated reverse launch
settings stayed the same. The fresh run is excluded from the table.
Check launch metadata when reproducing close results. Debug paths can
change binary hashes across checkouts.

From the new benchmark root, run the following Bash commands. Set `out`
outside either checkout. The check commands passed all 63 cases on both
seeds, with zero error on outputs and input gradients against FP64
PyTorch autograd on both sides. They include three replays of each mode,
input and seed mutation checks, zero seeds and subsequent nonzero seeds.

```bash
export CUDA_VISIBLE_DEVICES=1 TRITON_CACHE_AUTOTUNING=1
export TRITON_PTXAS_PATH=/usr/local/cuda-12.9/bin/ptxas
out=$(mktemp -d)
ops=(--op split --op split-prefix --op split-multi --op split-prefix-multi
     --op helion-split --op tensor-split --op tensor-split-multi --op split-lb --config all)
run_splits() {
  local label=$1 dtype
  shift
  mkdir -p "$out/$label"
  for dtype in float32 bfloat16 float16; do
    python run-benchmark.py generative-recommenders "${ops[@]}" \
      --dtype "$dtype" --repetitions 17 --output "$out/$label/$dtype.json" "$@" || return 1
  done
}
for seed in 42 137; do
  run_splits "check-$seed" --check-only --check-replays --seed "$seed"
done
for run in 1 2 3; do run_splits "after$run" --seed 42; done
run_splits step-after --mode step --seed 42
python benchmarks/generative-recommenders/repros/split_ownership.py \
  --dump-dir "$out/ownership" > "$out/ownership.jsonl"
```

To recreate the baseline, set `before_root` to a second clean checkout
at `0b13caa` with both submodules initialized. In the same shell run

```bash
(
  cd "$before_root" || exit 1
  for run in 1 2 3; do run_splits "before$run" --seed 42; done
  run_splits step-before --mode step --seed 42
)
compare=benchmarks/generative-recommenders/compare.py
python "$compare" --before "$out"/before{1,2,3}/*.json \
  --after "$out"/after{1,2,3}/*.json > "$out/compare.csv"
python "$compare" --before "$out"/step-before/*.json \
  --after "$out"/step-after/*.json > "$out/step.csv"
```

The [upstream test setup](README.md#upstream-tests) describes the pytest
exports and the separate FBGEMM environment. All 22 fork tests, 15 upstream
checks with 16 subtests, and the tracing test passed. Use the main
environment for the fork and the FBGEMM environment for the last two
commands, from `generative-recommenders-vtc`.

```bash
tests=generative_recommenders/ops/tests
python -m pytest -q "$tests/vtc_jagged_test.py" -k split
# In the FBGEMM environment
run_upstream_tests() {
  python -c 'import fbgemm_gpu, pytest, sys; sys.exit(pytest.main(sys.argv[1:]))' -q "$@"
}
run_upstream_tests "$tests/jagged_multirow_test.py" "$tests/jagged_helion_test.py" \
  "$tests/jagged_tensors_test.py" -k 'split or JaggedHelionSkipLeftTest or default_selection_matches_singlerow'
run_upstream_tests "$tests/triton_fake_trace_test.py" -k split
```
