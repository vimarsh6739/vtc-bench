# Two-key draft attention

Run `python benchmarks/dflash_replay/dflash_replay.py` with CUDA PyTorch, VTC and Enzyme-JAX. One scalar query attends to two fixed keys and values. The example binds the generated query VJP with `vtc.torch.autograd`, checks eager and full-graph compiled gradients against a PyTorch replay, and makes one update toward the verifier’s prediction. The expected gradient is −0.8.

[Batch and schedule benchmark](../dflash_vjp/README.md) · [Upstream DFlash window kernel](../dflash_window_vjp/README.md)
