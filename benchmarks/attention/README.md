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

## Isolate TTIR optimizations

Each run uses a rolled loop and checks the forward output and all gradients
against FP64. The control uses VTC's default pipeline. The other three
variants set `readonly_args=("K", "V")`, `allow_fp16_dot=True`, or both on
`vtc.autodiff`. Only the post-AD options differ. `--triton-opts both`
runs VTC's native TTIR optimization steps on the primal and derivative.
`--triton-opts none` skips those two extra steps. Both use Triton's regular
backend compilation. The four cases below default to `both`.

```sh
run=$(mktemp -d)
for placement in both none; do
    for method in stream-control stream-reload stream-fp16-dot stream-reload-fp16-dot; do
        for n in 128 256; do
            python benchmarks/attention/attention_vjp.py "$method" --n "$n" \
                --triton-opts "$placement" --resources "$run/resources.csv" \
                --csv "$run/checks.csv" --timings "$run/$method-$placement.csv" \
                --dump "$run/$placement/$n"
        done
    done
done
```

- `stream-reload` declares K and V immutable in the combined reverse kernel.
  They are arguments 2 and 4 of `(Q, dQ, K, dK, V, dV, O, dO)`. All inputs,
  outputs and gradient buffers have separate storage in this launcher.
  The pass can reload the same masked tiles during the reverse loop.
- `stream-fp16-dot` allows FP16 inputs for promoted dot products with FP32
  accumulation. This is an approximation. Very small cotangents can lose
  precision, and a large cotangent can overflow.
- `stream-reload-fp16-dot` enables both options. The resources file records
  the number of tapes and reserved scratch bytes per Triton program.

All variants check the output and all three input gradients. Their timing
includes seed restoration and zeroing the input gradient buffers.
