# Flash Linear Attention

Both submodules use the [same fork](https://github.com/vimarsh6739/flash-linear-attention).
`fla-ref` holds the frozen reference. `fla-vtc` uses VTC-generated backward kernels.
The parent commit pins both revisions.

## Setup

Start in the repository root with CUDA PyTorch installed. Use the VTC,
Triton-enabled Enzyme and Triton wheels for your Python environment.
The tested stack used Python 3.13, PyTorch `2.12.0a0+git0d62256` and
Triton `3.9.0+git5155a9a3`.

```sh
git submodule update --init --recursive fla-ref fla-vtc
python -m pip install --find-links /path/to/wheels -r benchmarks/fla/requirements.txt
```

Both checkouts import as `fla`. Leave them uninstalled and select one
checkout per Python process. To inspect the integration history, run
`git -C fla-vtc log --oneline "$(git -C fla-ref rev-parse HEAD)..HEAD"`.
