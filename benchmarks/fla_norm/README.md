# Q/K normalization in Flash Linear Attention

Run the original [chunk Kimi Delta Attention](https://github.com/fla-org/flash-linear-attention/tree/6511ea3ecf7c3b390b15391e670d5bdcb657d914/fla/ops/kda) with FLA's built-in Q/K normalization, then with the paired normalized tensors and generated pullback. [kda.py](kda.py) checks the output and all five input gradients on the same inputs. [bench.py](bench.py) times the normalization methods in isolation, including direct AD of the upstream kernel.

Run from this folder with CUDA PyTorch, VTC, JAX MLIR bindings and the Triton-enabled Enzyme-JAX wheel. The saved-state pullback runs the Transform interpreter and Enzyme passes through the wheel’s Python FFI.

The `fla` control uses the stock forward and backward. The `combined` method runs the same forward, then differentiates FLA’s block kernel with an explicit reduction axis. Above 512 columns it uses one row per program. The separate upstream row kernel’s flattened sum produces `tt.reshape ... allow_reorder` in Triton 3.9, which the tested Enzyme-JAX parser rejects.

```sh
git clone https://github.com/fla-org/flash-linear-attention.git /tmp/fla-kda
git -C /tmp/fla-kda checkout 6511ea3ecf7c3b390b15391e670d5bdcb657d914
python -m pip install einops 'transformers>=5.6.2,<6'
export PYTHONPATH="/tmp/fla-kda:${PYTHONPATH}"
export FLA_CACHE_MODE=disabled
python kda.py --output /tmp/fla-kda.csv
python bench.py --output /tmp/fla-qk
python plot.py /tmp/fla-qk/timings.csv /tmp/fla-qk.png
```

`python -m pytest test_fold.py` checks the finite-input specialization’s zero-sum matcher. [Archived measurements and reproduction details](https://github.com/vimarsh6739/triton/tree/b6493689730d174614c16a14a6be97ede816466d/benchmarks/fla_norm/results/fla-qk)
