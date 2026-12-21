# Q/K normalization in Flash Linear Attention

[bench.py](bench.py) measures normalization of Q and K at the input to Kimi
Delta Attention. It times the normalization kernels in isolation. It does
not time the attention layer.

The default comparison uses the [upstream FLA kernels](https://github.com/fla-org/flash-linear-attention/blob/6511ea3ecf7c3b390b15391e670d5bdcb657d914/fla/modules/norm/l2norm.py).
Both methods use the block kernel through width 512 and the row kernel above 512.

| Scope | `fla` | `combined` |
| --- | --- | --- |
| `full` | FLA forward and handwritten backward | One VTC combined forward and reverse launch per input |
| `backward` | FLA backward with saved normalized inputs and reciprocal norms | VTC recomputes from the inputs with `DuplicatedNoNeed` for the normalized output. The kernel still writes reciprocal norms. |

FLA uses its own autotuner. VTC differentiates the original forward JIT
function with its default pass pipeline and fixed launch settings. The
defaults are four warps and 16 rows per block for the block kernel.

Each sample measures a CUDA graph with four Q/K pairs by default. The CSV
reports microseconds per pair. Gradient initialization and seed copies run
in a separate graph outside the timed interval. The benchmark checks the
results against PyTorch in FP64 before and after timing and checks that
the inputs and original seeds are unchanged.

## Run the upstream comparison

Use the [VTC and Enzyme-JAX dependencies](../../README.md#artifact-evaluation)
and a matching Triton build. The tested Enzyme-JAX wheel uses Triton
[`5155a9a3`](https://github.com/triton-lang/triton/commit/5155a9a3901a8243f36b6af3377d8260c6e8405a).
The PyPI Triton 3.9.0 frontend emits `tt.reshape ... allow_reorder` for
the row kernel's `tl.sum(x * x)`. Enzyme-JAX rejects that syntax.
[Triton #12457](https://github.com/triton-lang/triton/pull/12457) changed
the lowering of reductions with no explicit axis. Check the wheel revision
because both frontends report `triton.__version__ == "3.9.0"`.

Run these commands from this directory with the matching wheel installed.

```sh
python -m pip show triton
git clone https://github.com/fla-org/flash-linear-attention.git /tmp/fla-kda
git -C /tmp/fla-kda checkout 6511ea3ecf7c3b390b15391e670d5bdcb657d914
python -m pip install einops 'transformers>=5.6.2,<6'
export PYTHONPATH="/tmp/fla-kda:${PYTHONPATH}"
export FLA_CACHE_MODE=disabled
python bench.py --scope full --output /tmp/fla-full
python bench.py --scope backward --output /tmp/fla-backward
python plot.py /tmp/fla-backward/timings.csv /tmp/fla-backward.png
```

## Saved-state experiments

The optional paired methods launch Q and K together. The `paired-ad`
variants use a custom saved-state pullback. The `finite` variant assumes
finite inputs and the `fold` variant also folds sums of zeros.
[kda.py](kda.py) compares this last variant with built-in normalization in
[upstream chunk KDA](https://github.com/fla-org/flash-linear-attention/tree/6511ea3ecf7c3b390b15391e670d5bdcb657d914/fla/ops/kda)
and checks the output and all five input gradients.

```sh
python bench.py --methods fla paired-fla paired-ad paired-ad-finite paired-ad-fold --output /tmp/fla-paired
python kda.py --output /tmp/fla-kda.csv
python -m pytest test_fold.py
```

[Archived saved-state measurements](https://github.com/vimarsh6739/triton/tree/b6493689730d174614c16a14a6be97ede816466d/benchmarks/fla_norm/results/fla-qk)
