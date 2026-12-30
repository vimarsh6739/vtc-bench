# Mamba reverse kernel timings

On the RTX 5090, VTC dev41 took **0.720× the handwritten kernel time**
across 116 comparisons, down from 1.613× on stock dev38. This is a
**2.24× speedup over stock VTC**. The count of faster generated
derivatives rose from 21 to 107. The nine remaining losses were SwiGLU.
These are geometric means over the [first complete sweep](../kernel-results/backward.csv).
The [five-sweep comparison](../kernel-results/mamba-dev39.csv) for the
earlier dev39 revision gives 2.21× over stock.

Each size covers 22 FP32, 18 FP16 and 18 BF16 cases. Both segment sums
use FP32 only. We skipped angle-dt and SISO because their primals use
inline PTX. Only named Triton kernels count. PyTorch initialization,
reductions, copies and autotuning are excluded. This matters for the
handwritten chunk cumsum, whose separate PyTorch prefix step is excluded.

| Selected large cases | Stock µs | dev41 µs | Handwritten µs in dev41 run |
| --- | ---: | ---: | ---: |
| Gated norm without gate, BF16 | 26.272 | 3.392 | 3.968 |
| Gated norm, FP32 | 43.169 | 5.152 | 7.904 |
| Gated chunk scan, BF16 | 41.729 | 10.432 | 12.032 |

## Where the speedup came from

The [fixed launch controls](../kernel-protocol.md#which-vtc-options-helped)
favor keeping the zeroed-gradient contract. Saving additional final outputs
did little. Saving FP32 entering states eliminated replay of the recurrence.
Independent reverse tile searches helped account for very different
memory and reduction costs in the backward pass.

In a separate [staged sweep](../kernel-results/stages.csv), the geometric
mean relative to handwritten fell from 1.613 to 1.232 after the first four
tile searches and state reuse. It reached 0.776 with all dev39 operator
changes on the original compiler, 0.751 after VTC passed outer strides
and 0.731 with the dev39 compiler. The [compiler notes](../compiler-evidence.md)
explain the conditions for reloading statistics and eliminating seed clears.

[Forward plus backward](../kernel-results/training.csv) improved 1.69×
over stock and took 0.826× handwritten time. For the large gated BF16
scan, saving the unscaled history adds 1 MiB. The forward increased from
4.864 to 5.760 µs while the sum fell from 46.208 to 16.096 µs.
See the [storage notes](README.md#saved-tensors-and-work-outside-the-measured-kernels).

## Longer chunks in dev42

The separate [Mamba2 shape sweep](../kernel-results/mamba2.csv) exposed
a larger gap. For BF16, the gated 256-token scan took 1,337.65 µs on
stock and 213.73 µs on dev41 against 69.41 µs handwritten. In targeted
dev42 measurements the gated scan took about 83 µs. The ungated scan
went from 687.75 to 189.57 to about 68 µs against 61.25 µs handwritten.
The latter now saves 16 MiB of FP32 history. These pilots are separate
from the 116-case comparison. The current pin also changes BMM, chunk
state and normalization. The full matrix has not been rerun on dev42.

## Reproduce

Use the [two environments](../kernel-protocol.md). Repeat with
`--large`, with each of `fp32`, `fp16` and `bf16`, and with
`--phase training` for both directions. Give each report its own name.

```sh
python run-benchmark.py mamba --op all --config all --no-inline-ptx \
  --tune-kernels --dtype fp32 --phase backward --seed 42 \
  --report results/mamba-normal-fp32-1.json
```

The current driver also accepts `--mamba2` as a separate size.
