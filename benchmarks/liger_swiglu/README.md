# Liger SwiGLU backward

The [pinned Liger SwiGLU](https://github.com/linkedin/Liger-Kernel/blob/cc29eda82744aece335c1ca4bd3ace5c9d768048/src/liger_kernel/ops/swiglu.py) supplies the forward kernels, launch settings and MLP. `vtc.torch.autograd` differentiates the selected forward kernel. The [handwritten reference](handwritten.py) uses the same backward formula and launch geometry as Liger and stores `da` and `db` in separate buffers. Both implementations must preserve the activations and incoming cotangent.

The upstream backward at this revision overwrites both saved inputs. For example, at `a = 0` and `b = 2`, the derivative of `a² + SiLU(a) * b` with respect to `a` is 1. If the square's backward reads the overwritten value of `a`, it returns a total of 3. Historical rows labeled `liger` used that destructive backward and should be excluded from comparisons. New results label the out-of-place reference `handwritten`.

Run from this folder with CUDA PyTorch, VTC and its Enzyme-JAX extension.

```sh
git clone https://github.com/linkedin/Liger-Kernel.git /tmp/Liger-Kernel
git -C /tmp/Liger-Kernel checkout cc29eda82744aece335c1ca4bd3ace5c9d768048
export PYTHONPATH="/tmp/Liger-Kernel/src:${PYTHONPATH}"
python checks.py /tmp/liger-checks
python liger_swiglu.py --mlp
python kernel_only.py --seed 173 > /tmp/backward-173.csv
python kernel_only.py --seed 917 > /tmp/backward-917.csv
python liger_swiglu.py --production-only
```

**Backward kernel latency** comes from `kernel_only.py` on the Blackwell tiled path. Each timed CUDA graph contains one backward launch at 3,072 × 12,288 BF16. The script captures VTC's compiled pullback from the PyTorch binding, checks both kernels against FP64 with NaN-filled gradient destinations and reuses the same addresses. Buffer preparation, allocation, forward and compilation are outside CUDA events. Each seed uses 35 warmups and 151 timed samples per kernel, shuffling their order within each round.

**Forward and backward latency** comes from `liger_swiglu.py`. It includes GPU work such as the PyTorch gradient fills. `--mlp` checks both pullbacks against FP64 in the upstream MLP.

The writeback ablation compares successive changes to the backward pass.

| Mode | Output and gradient handling |
| --- | --- |
| `replay_output` | Explicit `arg_activities` keep the output `Duplicated` in `vtc.torch.autograd`. The VJP writes a temporary primal output, consumes a cloned seed and accumulates into zeroed gradients. |
| `consume_seed` | The binder explicitly uses `DuplicatedNoNeed` for the output. The VJP omits the primal store and consumes a cloned seed. The gradient store optimization still applies. |
| `generated` | The default `vtc.torch.autograd` path omits the output store and borrows the incoming contiguous seed for this read-only pullback. VTC initializes gradients to zero. The compiler proves each element has a unique writer and emits two direct stores. |
| `overwrite` | A benchmark control writes gradients to fresh, uninitialized buffers. This also skips the two PyTorch zero fills. |
| `donate` | The kernel writes gradients into the two input buffers, consuming them. |

The first three modes use the same PyTorch wrapper, Triton kernel and launch settings. The benchmark checks that `consume_seed` and `generated` produce identical outputs and gradients. The last two stages specialize TTIR from raw `vtc.autodiff` with the JAX MLIR bindings. The [Lean proof](LigerAddresses.lean) covers address uniqueness.

The checks cover both evaluation orders of the square example, repeated backward, prefilled gradients, the same tensor in both input slots, and contiguous and transposed incoming cotangents. A transposed cotangent still needs a contiguous copy. Peak memory is measured separately with a contiguous BF16 seed. Only the explicit `donate` ablation may consume activations.

```sh
python liger_swiglu.py --production-only --modes replay_output consume_seed overwrite donate stable > /tmp/liger-summary.csv
python checks.py /tmp/liger-checks
python plot.py /tmp/liger-summary.csv /tmp/liger-checks/backward-memory.csv /tmp/liger.png
```

Inspect `sigmoid-tail.csv` separately from the production timings. The `generated` and `overwrite` derivatives can produce NaNs for large negative inputs. The `stable` ablation changes the sigmoid arithmetic before differentiation and checks both gradients against FP64.

[Historical measurements](https://github.com/vimarsh6739/triton/tree/b6493689730d174614c16a14a6be97ede816466d/benchmarks/liger_swiglu/results) use the destructive upstream reference.
