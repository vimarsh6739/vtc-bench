# EquiTriton reverse kernel timings

On the RTX 5090, dev41 took **0.795× handwritten kernel time**, down
from 1.057× on stock dev38. This gives **1.33× over stock** across the
[first complete sweep](../kernel-results/backward.csv). Of 56 comparisons,
49 were faster, six tied and one was slower. Cumulative order two at
4,099 FP32 rows took 0.832 µs against 0.800 µs. A difference of one
timing tick is weak evidence of a slowdown.

The sweep covers 14 nontrivial backward pairs at 4,099 and 131,072 rows
in FP32 and FP64. The constant projection and the PyTorch backward are
controls. Both sides are checked against an independent FP64 oracle.
See the [order-eight correction and cumulative seed order](integration.md#frozen-source-discrepancies).

| Selected 131,072-row cases | Stock µs | dev41 µs | Handwritten µs in dev41 run |
| --- | ---: | ---: | ---: |
| Fused orders 0–2, FP32 | 11.584 | 1.887 | 1.920 |
| Fused orders 0–2, FP64 | 18.528 | 6.720 | 6.880 |
| Direct order 10, FP64 | 307.363 | 131.937 | 310.243 |

## Where the speedup came from

The [VTC option checks](../kernel-protocol.md#which-vtc-options-helped)
favor providing only the needed seeds and keeping the zeroed-gradient
contract. For the 28 large cases, the [launch comparison](../kernel-results/geometry.csv)
gave geometric mean dev41 times of 204.82 µs with the original grid,
10.50 µs with a compact grid and 7.69 µs with independent Triton tuning.
We use the tuned schedule on both sides for the main comparison.

At fixed geometry, proving that discarded seeds were safe to leave
untouched reduced the FP32 fused kernel from 13.408 to 2.336 µs.
The compiler also found common factors across projection columns before
AD. See the [proofs, numerical constraints and measurements](../compiler-evidence.md).

## Narrow precision in dev42

Direct orders 4–10 now form powers in FP32 for FP16 and BF16 inputs.
In a [separate pilot](../kernel-results/narrow-pilot.csv), the relative
L2 forward error for direct order 10 at 131,072 BF16 rows fell from
0.01823 to 0.00166. The frozen BF16 forward also fails this case.
We exclude it from comparisons with handwritten code. The primary
FP32 and FP64 table predates the dev42 compiler and its additional
product sharing. The full matrix has not been rerun on dev42.

## Reproduce

Use the [two environments](../kernel-protocol.md). Repeat with 4,099
rows and FP64. Choose a unique report name for each run.

```sh
python run-benchmark.py equitriton --single-kernel --rows 131072 \
  --schedule tuned --dtype fp32 --seed 42 \
  --report results/equitriton-131072-fp32-1.json
```
