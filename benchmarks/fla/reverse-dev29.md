# Four FLA reverse kernels with VTC dev29

Pack and unpack share a definition. This comparison covers five backward launches on an
RTX 5090. Each row measures one named kernel in µs. **VTC / FLA** uses the original
handwritten launch for that input. Lower is faster. The dev28 control uses the earlier
benchmark's caller hints and launch. Dev29 uses the new reverse autotuners. Launches
are tile size, warps and stages. Tuning decisions can vary.

| Kernel | FLA | VTC dev28 | VTC dev29 | VTC / FLA | FLA launch | Dev28 launch | Dev29 launch |
|---|---:|---:|---:|---:|---:|---:|
| Beta sigmoid | 0.928 | 1.024 | 0.864 | 0.931× | 2048/8/3 | 2048/8/3 | 256/4/3 |
| Pack | 4.960 | 5.632 | 4.671 | 0.942× | 512/4/3 | 512/1/3 | 512/1/3 |
| Unpack | 4.832 | 5.728 | 4.544 | 0.940× | 512/4/3 | 512/8/3 | 512/2/3 |
| Householder | 52.481 | 60.225 | 51.873 | 0.988× | 32/4/1 | 32/4/1 | 32/4/2 |
| RWKV7 mix | 4.288 | 4.640 | 4.288 | 1.000× | 1024/4/3 | 2048/4/3 | 4096/16/3 |

## What changed

All four callers enable `fast_math=True`, name their zero-initialized input gradients
in `zeroed_grad_args` and pass the output seeds through `DuplicatedNoNeed.from_seed`.
Each caller still initializes its gradients. The older benchmark had these hints, while
the older FLA-VTC wrappers used only a subset. Each reverse operator now has its own
search with CUDA graph timing on NVIDIA. The forward operators and their saved tensors
are unchanged.

* **Beta sigmoid.** The reverse tile fell from 2048 to 256 elements for 65,536 BF16
  values. This increased the grid from 32 to 256 programs. The seed is FP32.
* **Pack and unpack.** The
  [Enzyme change](https://github.com/EnzymeAD/Enzyme/commit/716ea82b77f0c50e781ba0663666d555727670ce)
  recognizes a single output store that a guard can skip but no path can repeat. When
  the final shadow is dead, Enzyme omits the seed clear and its barrier. One atomic
  input-gradient update remains. At fixed launches, pack fell from 5.632 to 4.672 µs
  and unpack from 5.728 to 5.088 µs. The two-warp unpack launch accounts for the rest.
  Both use 8 left-padded sequences, length 1024, 6592 active tokens and 512 BF16
  features.
* **Householder.** Increasing the pipeline depth from one to two stages brought the
  recomputing reverse close to the original FLA time. The input has shape 2 × 1024 × 8
  × 64 in FP16 with a split size of 512. FLA receives 4 MiB of suffix matrices and
  writes FP32 gradients. VTC uses 6 MiB of internal scratch and writes FP16 gradients
  that the wrapper then casts. No caller-managed history was added.
* **RWKV7 mix.** Only dX and dPrev are timed for 8 × 1024 × 512 BF16 inputs. The
  coefficient derivative runs separately. The ordinary pullback already gathered its
  neighbors, so the benefit here comes from the launch. In a separate
  `saved_output_args` test at 4096/16/3, the
  [Enzyme-JAX change](https://github.com/EnzymeAD/Enzyme-JAX/commit/a4b4c9639f037a46fac4dc6df2a6a919d50f9b9a)
  removes two atomics by recognizing a disjoint write-only output. The saved-output
  path fell from 7.520 to 4.321 µs (1.754× to 1.008× FLA) and compiled to the same
  instructions as the borrowed-seed path. Possible aliases and modified weights still
  block this rewrite.

## Effect of launch and preparation

In the original setup, FLA can write beta gradients directly into an empty buffer and
receives a fresh copy of the RWKV7 seed. VTC uses a zeroed destination and borrows its
seed for both. Giving FLA the same launch as VTC brought beta to 0.736 µs and RWKV7 mix
to 4.000 µs. This leaves VTC at 1.174× and 1.072× of those respective FLA times. For
short kernels, even the operations immediately before the timed kernel matter.

The following control zeroes the destinations and passes seeds directly on both sides.
It reuses the exact VTC machine code and launch above. The last column uses FLA with
the **same launch** as VTC. Forcing two stages on handwritten Householder slows it
down, so its original launch remains the more useful reference.

| Kernel | Original FLA | Same-launch FLA | VTC dev29 | VTC / same-launch FLA |
|---|---:|---:|---:|---:|
| Beta sigmoid | 1.087 | 0.864 | 0.864 | 1.000× |
| Pack | 4.960 | 4.672 | 4.672 | 1.000× |
| Unpack | 4.960 | 4.736 | 4.545 | 0.960× |
| Householder | 52.319 | 68.993 | 51.969 | 0.753× |
| RWKV7 mix | 4.415 | 4.160 | 4.192 | 1.008× |

With matching preparation and launch settings, the beta gap disappears and RWKV7
differs by 0.032 µs. Both are sensitive to the work immediately preceding the timed
kernel.

## Measurement and verification

Each result is the median of nine interleaved rounds with alternating order. Each round
takes the median of the central 31 of 73 warmed CUDA graph replays. Only the named
kernel is timed. Initialization, copies, casts, autotuning, compilation and forward
costs are excluded. The two checkouts run in separate processes with identical inputs
and cotangents. Timing reuse requires matching machine code, launch, device, driver,
inputs and preparation. The main FLA, dev28 and dev29 columns use fresh timings.

Correctness uses independent CPU FP64 PyTorch derivatives. Maximum relative L2 errors
for dev29 were 0.166% for beta, zero for pack and unpack, 0.070% for Householder and
0.242% for RWKV7 mix. Instruction hashes identify code for caching. Recompiling 77
archived combined-reverse configurations across 38 definitions at fixed launch settings
changed only pack and unpack between dev28 and dev29. The saved-output RWKV7 case was
checked separately.

[FLA reference](https://github.com/vimarsh6739/flash-linear-attention/tree/c3a6da37f42cb3f000d5953a5a272bf3d736909f) ·
[FLA-VTC](https://github.com/vimarsh6739/flash-linear-attention/tree/5ea0b2280d4677acdad22862cf12cfe704685c0a) ·
[VTC dev28](https://github.com/EnzymeAD/vtc/commit/34470fd534e21662c43c092712b6fc451ecd4992) ·
[VTC dev29](https://github.com/EnzymeAD/vtc/commit/80a360a1c07281b327948e0cc6f8e86e6c14a621) ·
[Compiler wheel source](https://github.com/EnzymeAD/Enzyme-JAX/commit/ba5a9be7982b424928990f2955d511d4661db8be)

Tested on an RTX 5090, driver 575.57.08, Python 3.13, PyTorch `2.12.0a0+git0d62256`,
Triton `3.9.0+git5155a9a3` and CUDA 12.9 ptxas.
