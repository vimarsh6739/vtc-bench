# Reproducing the Mamba and EquiTriton timings

[Mamba results](mamba/performance.md) · [EquiTriton results](equitriton/performance.md) · [Comparison script](compare_kernels.py)

Each row compares a generated reverse kernel with all handwritten reverse
kernels needed for the same cotangents. **A time ratio below 1 favors VTC.**
Speedup is the stock VTC time divided by optimized VTC time. A change in
the independently chosen handwritten tile can affect the time ratio.

## Software and hardware

The measurements used a GeForce RTX 5090 (SM 120), driver 575.57.08,
CUDA 12.9, ptxas 12.9.86, Python 3.13.13, PyTorch
`2.12.0a0+git0d62256` and Triton `3.9.0+git5155a9a3`.
The primary backward comparisons used one card. A second RTX 5090 ran
the Mamba training, library-policy and fusion controls. Both arms of each
comparison ran on the same GPU. The GPU was reserved for one worker
at a time. The JSON identifies the GPU, assembler, compiler binaries
and per-launch code. Clock frequencies were not locked.

| Version | vtc-bench | VTC | Enzyme wheel |
| --- | --- | --- | --- |
| Stock | [02c2e10](https://github.com/vimarsh6739/vtc-bench/commit/02c2e104dcdda695b525403213d4534abf8be468) | [dev38](https://github.com/EnzymeAD/vtc/commit/48d14b783bb7d03b59fecece4dd3e6061e1307ae) | [`0.0.10+vtc.8541ed3ef.716ea82b7`](https://github.com/EnzymeAD/Enzyme-JAX/commit/906afc7f36e85f09b6d308b59cc4c7dc35cfbea2) |
| Intermediate | [cd7b5b9](https://github.com/vimarsh6739/vtc-bench/commit/cd7b5b99c86e9ad7742b5836bdcb43ca11e82c25) | [dev39](https://github.com/EnzymeAD/vtc/commit/9bdd10e9c4df579bf101309385454435ef32199d) | [`0.0.10+vtc.32615a017.716ea82b7`](https://github.com/EnzymeAD/Enzyme-JAX/commit/f6509a75ec7f8f968e91715b5a7faef029d6b968) |
| Intermediate | [e35b28e](https://github.com/vimarsh6739/vtc-bench/commit/e35b28ed4fd886267d6fa1c0163f0f8c860442db) | [dev40](https://github.com/EnzymeAD/vtc/commit/c9cf911acf0101965a3344c3fbfc51c65f1230f6) | [`0.0.10+vtc.2f36725b6.716ea82b7`](https://github.com/EnzymeAD/Enzyme-JAX/commit/e29c6e0122d357f13f51a2247cbe2c3c5e9d992a) |
| Optimized | [9ead6b7](https://github.com/vimarsh6739/vtc-bench/commit/9ead6b7215901227042c86a504fd37acc63b4f39) | [dev41](https://github.com/EnzymeAD/vtc/commit/385f6d9ccf8018214bf1cb79c8fdaeaba68524f6) | [`0.0.10+vtc.55b5dd7c3.716ea82b7`](https://github.com/EnzymeAD/Enzyme-JAX/commit/8358344de9cdcf5c20805e11047889f58d117ad7) |

The table identifies the versions in the main comparison. The current
[dev42 pin](https://github.com/vimarsh6739/vtc-bench/commit/0fbd047c9b50c29565cbe9d34c08b090954865be)
includes further changes with operator tests and targeted measurements only.
Stock includes the measurement changes on the original operator pins.
Stock and dev41 have identical benchmark drivers, adapters, input generators,
oracles and validation limits. All compiler builds use the same
[Enzyme revision](https://github.com/EnzymeAD/Enzyme/commit/716ea82b77f0c50e781ba0663666d555727670ce).
The dev38 checkout [differs from the initial artifact pin](https://github.com/EnzymeAD/vtc/compare/63577cc67a7226302efb44e7ead15c5ba1355f87...48d14b783bb7d03b59fecece4dd3e6061e1307ae)
only in dashboard and CI files. The prebuilt VTC and Enzyme wheels
are local builds. The source installer uses a preserved build commit
that only changes the version in `BUILD`.

## Set up two environments

Start with two copies of the same CUDA PyTorch and Triton environment.
Use the [VTC build prerequisites](https://github.com/EnzymeAD/vtc/blob/385f6d9ccf8018214bf1cb79c8fdaeaba68524f6/README.md#install)
for source builds. From the repository root, create both benchmark trees.

```sh
git worktree add --detach ../stock 02c2e104dcdda695b525403213d4534abf8be468
git worktree add --detach ../optimized 9ead6b7215901227042c86a504fd37acc63b4f39
for tree in ../stock ../optimized; do
    git -C "$tree" submodule update --init -- mamba-ref mamba-vtc equitriton-ref equitriton-vtc
done
```

Run the following in each benchmark tree with its own environment
activated. Use a fresh VTC directory for each version.

```sh
if [ "$(basename "$PWD")" = stock ]; then
    revision=48d14b783bb7d03b59fecece4dd3e6061e1307ae
else
    revision=385f6d9ccf8018214bf1cb79c8fdaeaba68524f6
fi
source_tree="../vtc-$revision"
git clone https://github.com/EnzymeAD/vtc.git "$source_tree"
git -C "$source_tree" checkout --detach "$revision"
python "$source_tree/scripts/install_enzyme.py"
python -m pip install -e "$source_tree" -r benchmarks/mamba/requirements.txt -r benchmarks/equitriton/requirements.txt
```

Alternatively, install the matching local wheels in each environment.

```sh
python -m pip install --find-links "$WHEELS" -r benchmarks/mamba/requirements.txt -r benchmarks/equitriton/requirements.txt
```

## Measure

Set the same device and toolchain for both versions. The primary runs
used the default floating-point contraction policy of this Triton build
(off). The fusion control sets **both** `TRITON_ALLOW_FP_FUSION=1`
and `TRITON_DEFAULT_FP_FUSION=1` in both processes. Keep these settings
separate when comparing reports.

```sh
export CUDA_VISIBLE_DEVICES=1
export TRITON_F32_DEFAULT=ieee NVIDIA_TF32_OVERRIDE=0
export TRITON_PTXAS_PATH=/usr/local/cuda-12.9/bin/ptxas
export TRITON_PTXAS_BLACKWELL_PATH="$TRITON_PTXAS_PATH"
unset TRITON_ALLOW_FP_FUSION TRITON_DEFAULT_FP_FUSION
unset TRITON_CACHE_AUTOTUNING MAMBA_DETERMINISTIC PATCH_E3NN
mkdir -p results
```

Run the commands in the two results pages from each tree. The dev41
tables use the first complete process pair per configuration. The
[earlier Mamba comparison](kernel-results/mamba-dev39.csv) uses five
process pairs per configuration on dev38 and dev39. The handwritten
and generated workers select launch configurations
independently. Triton can reuse compiled binaries across runs. Both start from the same CPU
tensors and seeds. Validation uses CPU FP64 reference derivatives,
input fingerprints, zero cotangents and repeated backward calls.
Use seed 42 for timings. The second-seed checks use 6739.

Every candidate runs with its required buffer resets. The tuner scores
the named kernel on the middle 17 of 29 replays. Each selected kernel
then gets a separate measurement. The profiler records CUDA activity
in three trials. Each trial takes the median of its middle 17 replays
out of 29 for Mamba and 59 for EquiTriton. Each process contributes the
median of those three medians. The per-case time is the median over
processes for each arm. Divide those times to form the ratio. Geometric
means weight each case equally within a shape and dtype. The CSV range
uses minimum and maximum **paired process ratios**. Only the repeated
comparisons measure process-to-process variation. Very small gaps,
especially around 0.03 µs, can be timing noise.

Compilation, graph capture, autotuning, Python overhead, GPU idle gaps,
PyTorch fills, copies, casts and separate reductions are outside the
reported kernel scope. A store, atomic, recomputation or spill inside
a measured kernel counts. For Mamba training, sum the named forward and
reverse kernel durations in each replay before taking medians. Packed
variable-length segment sums use eager replay on both sides. The remaining
cases use CUDA graph replay. The timings describe kernels and do not
predict end-to-end model throughput.

## Which VTC options helped?

The [launch controls](kernel-results/knobs.csv) hold the FP32 tile and
warp count fixed on dev38. They cover both shapes and three sweeps.
These are ratios to the unchanged VTC launch. The handwritten time
does not enter this comparison.

| Change | Mamba | EquiTriton |
| --- | --- | --- |
| Remove the existing `zeroed_grad_args` contract | 1.148× over 44 cases | 1.093× over 28 cases |
| Supply additional final values with `saved_output_args` | 1.001× over 36 cases | 2.112× over 28 cases |

Keep the existing zero contract where the gradient buffer is fresh.
The initialization itself is outside the timer. Knowing that the old
value is zero can save a read in the kernel. VTC infers when it can
reread immutable CUDA inputs from disjoint storage. The raw API in these
revisions has no public `readonly_args` option. Marking an input
`Const` would drop its gradient. We kept every requested input active.

Supplying the final Mamba outputs left the executable instructions
unchanged in all 36 cases. The other eight are segment sums whose
consumer retains logs instead of the corresponding exponentials.
For EquiTriton the effect was concentrated in the 20 direct projections
(2.856×). Packing the seed and omitting the unused output matters there.

Saving an **intermediate** can change which work survives AD. For
example, a scan needs the unscaled FP32 history product for its scale
gradient. The final output cannot recover it after the residual and
gate. The [training measurements](kernel-results/training.csv) include
the cost of writing that extra state in the primal. The [stage
measurements](kernel-results/stages.csv) separate operator changes from
VTC and compiler changes. For a single pass at the same launch geometry
see the [compiler evidence](compiler-evidence.md).

## Compare

Run [compare_kernels.py](compare_kernels.py) from this results revision.
Use a separate pair of globs for each suite, size, dtype, phase and policy.

```sh
python benchmarks/compare_kernels.py \
    --before ../stock/results/mamba-large-fp32-*.json \
    --after ../optimized/results/mamba-large-fp32-*.json \
    --csv results/mamba-large-fp32.csv
```

For Mamba training, pass `--scope forward_triton`,
`--scope backward_triton` or `--scope training_triton`. The script
rejects incomplete reports, changed reference revisions, mismatched
inputs and mixed binaries within one version. It ranks the largest
original slowdowns first. Keep the full accuracy diagnostics for cases
that fail either implementation's limits.
