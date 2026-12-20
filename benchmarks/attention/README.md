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

All four cases run the same rolled kernel and check the output, dQ, dK and
dV against FP64. They vary automatic replay and FP16 dot rounding through
`vtc.autodiff`. The `stream-reload` case runs the same defaults as `stream-rolled`.

| Case | Automatic replay | FP16 dot rounding |
| --- | --- | --- |
| `stream-control` | Off | Off |
| `stream-reload` | On | Off |
| `stream-fp16-dot` | Off | On |
| `stream-reload-fp16-dot` | On | On |

By default, `--triton-opts both` runs VTC's native TTIR optimizations on the
primal and derivative. `--triton-opts none` skips those two steps. Both settings
retain the Enzyme passes and Triton's regular backend compilation.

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

All inputs, outputs and gradient buffers have separate storage in this launcher.
VTC can therefore identify immutable inputs and replay the masked K and V
loads in the reverse loop. The benchmark supplies no argument names or indices.
Use `auto_replay=False` to measure the cost of keeping those tiles on tape.
The resources file records tape counts and scratch bytes per Triton program.

`allow_fp16_dot=True` permits FP16 inputs to promoted dot products with FP32
accumulation. This is an approximation. Very small cotangents can lose precision,
and a large cotangent can overflow. Generated-kernel timings include seed
restoration and zeroing the input gradient buffers.

## Skip fully masked causal tiles

`stream-bounded` stops after the key tile containing the last query in each
program. For query block `p` the loop visits
`min(ceil((p + 1) * M / S), ceil(N / S))` key tiles, with 16 queries per
block (`M`) and 32 keys per tile (`S`). The last tile still uses the causal and
sequence masks. At 33 tokens the three programs visit 1, 1 and 2 tiles
respectively. With `--no-causal` each program visits every key tile.

Compare `stream-bounded` with `stream-rolled` to isolate the loop bound.
`stream-bounded-control` and `stream-control` repeat the comparison with replay
disabled. The bound varies by program, so fewer tile visits need not reduce
the scratch space reserved for the longest loop.

```sh
run=$(mktemp -d)
for placement in both none; do
    for method in stream-rolled stream-bounded stream-control stream-bounded-control; do
        python benchmarks/attention/attention_vjp.py "$method" --n 512 --heads 16 \
            --triton-opts "$placement" --resources "$run/resources.csv" \
            --csv "$run/checks.csv" --timings "$run/timings.csv"
    done
done
```
