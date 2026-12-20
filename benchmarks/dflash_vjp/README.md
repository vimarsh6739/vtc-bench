# Batched one-query attention VJP

The [two-key example](../dflash_replay/) scales to 2,048 independent scalar queries with fixed keys and values. Compare the generated Triton backward and its handwritten counterpart using identical seeded, nonzero gradient buffers. Both outputs and accumulated gradients are checked against FP64 PyTorch.

Run from the repository root with CUDA PyTorch, VTC and Enzyme-JAX. The `ad_default` variant uses VTC’s current default. The `ad_previous` and `ad_licm` variants preserve the [historical reverse schedules](https://github.com/vimarsh6739/triton/tree/d3004dd29a69a38c5bbff0d4b351617788e8ad8d) without and with loop-invariant code motion and cleanup.

```sh
python benchmarks/dflash_vjp/benchmark.py --csv /tmp/dflash/widths.csv
python benchmarks/dflash_vjp/benchmark.py --keys 4096 --warps 2 4 8 16 --detach-shift --csv /tmp/dflash/warps.csv
python benchmarks/dflash_vjp/plot.py /tmp/dflash/warps.csv /tmp/dflash/warps.png
```

The warp sweep compares `ad_licm` with `ad_detached`, which adds `enzyme-triton-opt{fold-expanded-sum=false detach-softmax-shift=true}` immediately before AD. `--dump-ir DIR` saves the generated code. The [upstream windowed DFlash kernel](../dflash_window_vjp/) is a separate compiler reproducer. [Archived measurements and original reproduction commands](https://github.com/vimarsh6739/triton/tree/d3bff09221c5e31b155bbc14c6b0cd827baaa7e0/benchmarks/dflash_vjp/results)
