# Liger SwiGLU backward

The [original Liger SwiGLU](https://github.com/linkedin/Liger-Kernel/blob/cc29eda82744aece335c1ca4bd3ace5c9d768048/src/liger_kernel/ops/swiglu.py) supplies the forward kernels, launch settings, handwritten baseline and MLP. `vtc.torch.autograd` binds the selected upstream kernel to its generated VJP. `--mlp` runs the upstream model with the generated operation and checks its parameter pullback.

Run from this folder with CUDA PyTorch, VTC and its Enzyme-JAX extension.

```sh
git clone https://github.com/linkedin/Liger-Kernel.git /tmp/Liger-Kernel
git -C /tmp/Liger-Kernel checkout cc29eda82744aece335c1ca4bd3ace5c9d768048
export PYTHONPATH="/tmp/Liger-Kernel/src:${PYTHONPATH}"
python liger_swiglu.py --mlp
python liger_swiglu.py --production-only
```

The writeback ablation compares successive changes to the backward pass.

| Mode | Output and gradient handling |
| --- | --- |
| `replay_output` | Explicit `arg_activities` keep the output `Duplicated` in `vtc.torch.autograd`. The VJP writes a temporary primal output, consumes a cloned seed and accumulates into zeroed gradients. |
| `consume_seed` | The binder explicitly uses `DuplicatedNoNeed` for the output. The VJP omits the primal store and consumes a cloned seed. The gradient store optimization still applies. |
| `generated` | The default `vtc.torch.autograd` path omits the output store and borrows the incoming contiguous seed for this read-only pullback. VTC initializes gradients to zero. The compiler proves each element has a unique writer and emits two direct stores. |
| `overwrite` | A benchmark control writes gradients to fresh, uninitialized buffers. This also skips the two PyTorch zero fills. |
| `donate` | The kernel writes gradients into the two input buffers, consuming them. |

The first three modes use the same PyTorch wrapper, Triton kernel and launch settings. The benchmark checks that `consume_seed` and `generated` produce identical outputs and gradients. The last two stages specialize TTIR from raw `vtc.autodiff` with the JAX MLIR bindings. The [Lean proof](LigerAddresses.lean) covers address uniqueness.

The supplemental checks verify preservation of contiguous and transposed incoming cotangents across repeated backward calls. A transposed cotangent still needs a contiguous copy. Peak memory is measured separately with a contiguous BF16 seed.

```sh
python liger_swiglu.py --production-only --modes replay_output consume_seed overwrite donate stable > /tmp/liger-summary.csv
python checks.py /tmp/liger-checks
python plot.py /tmp/liger-summary.csv /tmp/liger-checks/backward-memory.csv /tmp/liger.png
```

Inspect `sigmoid-tail.csv` separately from the production timings. The `generated` and `overwrite` derivatives can produce NaNs for large negative inputs. The `stable` ablation changes the sigmoid arithmetic before differentiation and checks both gradients against FP64.

[Archived measurements and reproduction details](https://github.com/vimarsh6739/triton/tree/b6493689730d174614c16a14a6be97ede816466d/benchmarks/liger_swiglu/results)
