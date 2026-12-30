# Flash Linear Attention

Both submodules use the [same fork](https://github.com/vimarsh6739/flash-linear-attention).
`fla-ref` keeps the reference implementation at `0dd26ab0` with test-only
changes. `fla-vtc` uses VTC-generated backward kernels. Both suites check
repeated Based backward calls and restore `TRITON_F32_DEFAULT` after each
test. The parent commit pins both revisions.

## Setup

Start in the repository root with CUDA PyTorch installed. Use the VTC,
Triton-enabled Enzyme and Triton wheels for your Python environment.
The tested stack used Python 3.13, PyTorch `2.12.0a0+git0d62256` and
Triton `3.9.0+git5155a9a3`.

```sh
git submodule update --init --recursive fla-ref fla-vtc
python -m pip install --find-links /path/to/wheels -r benchmarks/fla/requirements.txt
```

Both checkouts import as `fla`. Leave them uninstalled and select one
checkout per Python process. To inspect the integration history, run
`git -C fla-vtc log --oneline "$(git -C fla-ref rev-parse HEAD)..HEAD"`.

## Dashboard quick suite

[History by compiler commit](https://enzymead.github.io/vtc/benchmarks/#benchmark-fla) ·
[Latest FLA speedups and PNG](https://enzymead.github.io/vtc/benchmarks/#suite=fla&scope=overview)

The quick suite checks the handwritten and VTC implementations against FP64.
Based measures the complete normalized backward pass, including gradient
initialization. Cross-entropy (saved LSE) and GRPO each measure one backward
kernel. The two timing scopes are labeled separately. Values above 1× mean
VTC was faster. Each run collects fresh samples in separate processes.

To collect just this group on one GPU, use a fresh output directory.

```sh
python benchmarks/dashboard/collect.py quick --suite fla --out results/fla-quick
python benchmarks/dashboard/build.py results/fla-quick/run.json --site results/fla-site
```

## Compare training operators

Run these commands from the repository root.

```sh
python run-benchmark.py fla --list              # list without running
python run-benchmark.py fla --op l2norm         # one operator
python run-benchmark.py fla                     # l2norm and chunk_gla
python run-benchmark.py fla --full              # every listed operator
```

The runner prints a table and writes `results/fla.csv`. Use `--output path.csv`
to keep a separate run. Each row compares the same operator and shape in two
sequential processes on the same GPU.

- **Time** is median forward plus backward latency in milliseconds. Speedup
  is reference time divided by VTC time. Compilation and Triton autotuning
  finish before measurement.
- **Peak MiB** is the extra memory allocated by PyTorch on CUDA during one
  training call above the baseline with inputs and output gradient resident.
- **Inputs** use the frozen FLA registry plus ten module cases. Each operator
  uses one shape, preferring `B8_T1024_H8_D64` and otherwise using its first
  registered shape. Inputs default to BF16. Seeds are fixed for inputs and
  the gradient of the first output.

The runner disables optional backend dispatch and checks for non-finite
outputs and gradients during warmup. Use FLA's tests for numerical correctness.

## Single backward kernels

The [dev29 measurements](reverse-dev29.md) compare five launches across
four FLA definitions with the pinned handwritten reference. They show how
launch settings, guarded stores and saved outputs affect kernel time.

## Cross-entropy and GRPO backward kernels

Run one case at a time on an idle NVIDIA GPU. CE uses 1,024 rows of
16,384 BF16 logits, with every seventh target ignored. GRPO uses four
sequences of 257 rows of 8,192 BF16 logits, with no completion mask.

```sh
python benchmarks/fla/loss_backward.py ce --combined
python benchmarks/fla/loss_backward.py ce
python benchmarks/fla/loss_backward.py grpo
```

For CE, `--combined` withholds the existing log-sum-exp (LSE) from the
VTC backward. The default declares `saved_output_args=("lse",)` and
passes `vtc.Const(lse)` when the forward LSE is available. The FLA
reference always receives its LSE. With
[VTC dev29](https://github.com/EnzymeAD/vtc/commit/80a360a1c07281b327948e0cc6f8e86e6c14a621),
combined reverse uses two row reductions. The saved LSE replaces the
maximum and leaves one reduction. The CE forward and saved state
stay unchanged.
The sum remains necessary because the stored FP32 LSE can lose the
normalization term at large logit offsets.

Each checkout runs in a separate process. The script checks the VTC
gradient against CPU FP64 autograd. It checks that each backward preserves
its inputs, upstream gradient and saved tensor. It records only the
named backward kernel in a warmed CUDA graph, excluding setup,
copies and gradient initialization. Each side reports the median of three
trial medians of 17 events. Lower VTC / FLA is better.

By default, `results/<loss>-backward.json` caches measurements for matching
inputs, seeds, saved state, GPU, launch, native code, Torch and Triton versions.
Tuning can switch between schedules. The cache keeps the earlier timings
for a schedule if it wins again. Install `llvm-readobj` to match the native
instructions independently of debug paths. Otherwise the cache requires an identical CUDA binary.
Use `--check-only` to skip timing, `--retime` to refresh both measurements
or `--output PATH` to keep separate results.

The VTC fork differentiates a loss-only replay with `fast_math=True` and a
borrowed loss cotangent. For one vocabulary tile, the target lookup and
the normalizer use the same FP32 logits. Their gradients add before the
final cast to the input dtype. The multi-tile case keeps an FP32 accumulator.

The cross-entropy and GRPO wrappers initialize their gradients to zero
and declare `zeroed_grad_args`. For GRPO, masked tokens and the final
timestep have no contribution. The backward autotuner chooses
the warp count for a single row up to 8,192 logits. The forward still saves
the selected log probability in FP32. Centering that logit before subtracting
the logarithm of the rescaled sum preserves small differences at large offsets.

[The experiment log](https://github.com/EnzymeAD/vtc/issues/7) reports
the named backward kernel time divided by the frozen FLA kernel time.

## Sinkhorn

```sh
python run-benchmark.py fla --op sinkhorn --output results/sinkhorn.csv
```

The VTC fork opts into `fast_math=True` for the Sinkhorn backward kernel.
Starting with dev23, the compiler detaches the shared maximum of each
log-softmax along the matching axis. It saves the normalized FP32 log
probabilities `y` and computes `dy - exp2(y) * sum(dy)` along that axis.
The derivative can round differently. For 20 iterations it saves 40
tiles per matrix, one per row or column normalization.

## Scheduling recurrent backward kernels

Starting with VTC dev24 the HGRN and shared fused recurrent backward kernels opt into
`fast_math=True`. FLA tunes `num_stages` alongside the existing warp and tile
choices. One stage keeps the original loop. With more stages the compiler
tries to start the next iterations' independent loads before updating the
state. It preserves the order of updates and seed clears, and runs leftover
steps in order. The compiler skips loops when it cannot prove that moving
the loads is safe.

Larger groups can increase register pressure and change reduction rounding.
The forward kernels, saved tensors and reference checkout are unchanged.

## Fused recurrent HGRN

```sh
python run-benchmark.py fla --op fused_recurrent_hgrn --output results/hgrn.csv
```

In VTC dev22, the compiler rewrites the three pointer increments as
`base + t * D` before AD. The reverse loop can reconstruct each address
and reload the gate. The FLA caller marks the zero-initialized `dx` and
`dg` buffers with `zeroed_grad_args=('x', 'g')`. VTC can then skip reading
the old gradients where it proves a single writer.

The generated backward kernel recomputes the FP32 hidden states and
saves them in scratch for the reverse loop. Handwritten FLA reuses the
previous output saved at the forward output precision. For BF16 inputs
this can change the gate gradient.

## LayerNorm and RMSNorm

```sh
python run-benchmark.py fla --op layer_norm --output results/layer_norm.csv
python run-benchmark.py fla --op rms_norm --output results/rms_norm.csv
```

The VTC fork tunes the backward row count independently of the forward.
For a weight or bias shared across rows, the default reverse pipeline sums
the FP32 contributions within each program before updating the shared
gradient. With 32 rows in a tile, each program issues one atomic add per
feature for each gradient. The timing above includes the forward pass.

## Simple GLA and Gated DeltaNet

```sh
python run-benchmark.py fla --op chunk_simple_gla --output results/chunk_simple_gla.csv
python run-benchmark.py fla --op chunk_gdn --output results/chunk_gdn.csv
```

Each row measures a multi-kernel operator. VTC differentiates each forward
Triton kernel independently. Both operators call `chunk_output_vjp`, which
borrows the output seed and allocates zeroed gradients for each backward.
Their state derivatives differ. Simple GLA uses `chunk_state_vjp`, which
also borrows its seed and tunes the key and value tile sizes independently
of the output kernel.

VTC optimizes two pairs of gradient dots in Gated DeltaNet's
recurrent state derivative. In the inter-solve derivative, the compiler
can sum each tile's rows before adding them to an FP32 vector. It uses
the specialized tile sizes to count iterations across linked loops.
The default limit is 16. This changes the order of FP32 additions, so
compare gradient errors on the same inputs and output seed.

In VTC dev21, the inter-solve derivative can also update dK without
atomics when one program owns the same tile in both loops. The first
loop writes its contribution into the zeroed gradient. A program barrier
orders that store before the solve loop reads and adds to the tile.
Keep the tile sizes, warp count and pipeline stages fixed when measuring
this compiler change.

Use the handwritten FLA timings as operator-level references. In Simple
GLA, the handwritten dK and dV kernels combine state and output terms.
In Gated DeltaNet, `chunk_gated_delta_rule_bwd_wy_dqkg` combines WY, state
and output terms. The timing gap alone cannot tell how much comes from
kernel fusion or the generated code for any individual derivative.

## Compare normalized causal backward kernels

The frozen registry omits parallel Based and ReBased. Run their pullbacks
on the same FP16 inputs in separate processes with one visible CUDA device.

```sh
python benchmarks/fla/causal_backward.py --op based
python benchmarks/fla/causal_backward.py --op rebased --seeds 1
```

The default shape is B=2, T=1024, H=8, D=32. The runner checks the output,
dQ, dK and dV against a dense FP64 PyTorch reference. Each relative L2
error must be below 0.005. It also checks that the inputs and output
cotangent are unchanged. By default it checks seeds 100 through 111,
then times seed 100. The ReBased command above uses only seed 100 because
the handwritten and generated FP16 kernels both overflow on seed 104.

Timing covers the entire normalized backward with gradient initialization
and excludes the original forward, compilation and autotuning. The runner
records the median and quartiles over 57 batches of 12 CUDA graph replays
in `results/<op>_backward.csv`. Set `--output` to change the path.

The FLA wrappers allocate zeroed dQ, dK and dV buffers on every backward
and declare `zeroed_grad_args=("q", "k", "v")`. Multiple value tiles
can contribute to the same gradient. Based also zeros both normalization
gradients. Triton resets the buffers between tuning trials. The full
backward timing includes the caller's zero fills.

Both operators tune backward independently of forward. Each tries 64×32
with four warps and two stages, 32×32 with two warps and three stages,
and 64×64 with four warps and two stages. They borrow the incoming
cotangents with `vtc.DuplicatedNoNeed.from_seed`. Set
`TRITON_PRINT_AUTOTUNING=1` on a cold run to see the selected configuration.

To collect errors for every seed without timing, use the following commands.

```sh
python benchmarks/fla/causal_backward.py --op based --check-only --first-seed 0 --seeds 2048
python benchmarks/fla/causal_backward.py --op rebased --check-only --first-seed 0 --seeds 2048
```

These commands write `results/<op>_checks.csv` before exiting nonzero on
any failed check. Expect failures for ReBased. Its small normalization
denominators can make dO exceed the FP16 range. Rounding the scaled Q
in the forward kernel can also lead to finite gradient errors.
