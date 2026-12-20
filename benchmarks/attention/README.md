# Causal attention backward

The forward- and reverse-mode checks share [this benchmark’s fused-attention kernel](06-fused-attention.py). Its optional query-block constant specializes the schedule before differentiation. The bounded pointer kernels in [attention_vjp.py](attention_vjp.py) isolate what happens when the key loop is rolled or unrolled. The reverse runs check the primal and all Q/K/V gradients against FP64 PyTorch attention.

Run from the repository root with CUDA PyTorch, VTC and a Triton-enabled Enzyme-JAX extension. Scheduled cases use VTC’s `pass_pipeline` with the original MLIR Transform programs. [Original Transform hooks](https://github.com/vimarsh6739/triton/tree/03bead828c7dbf4c6b478449eb27fcab6c8bc352).

```sh
python benchmarks/attention/06-fused-attention.py
python benchmarks/attention/attention_vjp.py tutorial-query-blocks --batch 2 --heads 8 --n 128
run=$(mktemp -d)
python benchmarks/attention/attention_vjp.py stream-pre-ad --n 113 --timings "$run/timing.csv"
python benchmarks/attention/plot_attention_vjp.py "$run/timing.csv" "$run/latency.png"
```

With the [staged wheel](../../README.md#artifact-evaluation), `stream-rolled --n 33` exercises a second key tile and passes the gradient checks. The dense `tutorial-static` case passes at 128 tokens. The unspecialized tutorial still exceeds the scratch offset range at that size. [Archived measurements and original reproduction commands](https://github.com/vimarsh6739/triton/tree/d3bff09221c5e31b155bbc14c6b0cd827baaa7e0/benchmarks/attention/results/attention-sm120)
