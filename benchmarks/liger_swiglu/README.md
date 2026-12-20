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
| `generated` | The default `vtc.torch.autograd` path infers `DuplicatedNoNeed` for the write-only output. Enzyme omits its store and still consumes the cloned seed. |
| `read_seed` | With explicit `DuplicatedNoNeed`, the benchmark also removes the seed clear and reads the original cotangent. |
| `overwrite` | Each element has a unique writer, so the kernel stores gradients into fresh, uninitialized buffers. |
| `donate` | The kernel writes gradients into the two input buffers, consuming them. |

The last three stages specialize the generated TTIR with the JAX MLIR bindings. The supplemental checks exercise ownership, repeated backward, peak memory and FP32 sigmoid tails. The [Lean proof](LigerAddresses.lean) covers address uniqueness.

```sh
python liger_swiglu.py --production-only --modes replay_output read_seed overwrite donate stable > /tmp/liger-summary.csv
python checks.py /tmp/liger-checks
python plot.py /tmp/liger-summary.csv /tmp/liger-checks/backward-memory.csv /tmp/liger.png
```

Inspect `sigmoid-tail.csv` separately from the production timings. The `generated` and `overwrite` derivatives can produce NaNs for large negative inputs. The `stable` ablation changes the sigmoid arithmetic before differentiation and checks both gradients against FP64.

[Archived measurements and reproduction details](https://github.com/vimarsh6739/triton/tree/b6493689730d174614c16a14a6be97ede816466d/benchmarks/liger_swiglu/results)
