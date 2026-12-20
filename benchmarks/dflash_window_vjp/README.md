# DFlash windowed decode compiler check

Compile the fork's actual [windowed Triton kernel](https://github.com/avinkumarUT/test-time-speculation/blob/bee77c8b469b75762ee829aa07bb846ec9afc682/python/sglang/srt/layers/attention/triton_ops/extend_attention.py#L704-L744) and request a query-only VJP. The 4,096-token window and head sizes match its TP8 serving path. This offline compiler check does not require a GPU or checkpoint.

Run from the repository root with CUDA PyTorch, VTC, Enzyme-JAX and an SM120-capable compiler. The reproducer uses the current VTC default reverse pipeline.

```sh
curl -fsSL https://raw.githubusercontent.com/avinkumarUT/test-time-speculation/bee77c8b469b75762ee829aa07bb846ec9afc682/python/sglang/srt/layers/attention/triton_ops/extend_attention.py -o /tmp/extend_attention.py
python benchmarks/dflash_window_vjp/check.py /tmp/extend_attention.py --ir-dir /tmp/dflash-ir
```

The checked-in source hash identifies the upstream kernel. An exit code of 0 means both stages compiled. The staged compiler produces the forward cubin, then exits 2 because it cannot prove a constant upper bound for the reverse tape. In a fresh `--ir-dir`, inspect `forward.ttir` and `reverse-input.mlir` for that failure. Older compilers that emit `reverse.mlir` and fail to parse `memref.alloc` also report exit 2. Other compiler failures report exit 1. [Archived measurements and reproduction details](https://github.com/vimarsh6739/triton/tree/b6493689730d174614c16a14a6be97ede816466d/benchmarks/dflash_window_vjp/README.md)
