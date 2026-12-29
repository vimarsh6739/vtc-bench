# NeMo correctness tests

The [comparison runner](README.md) needs only the benchmark environment
and OmegaConf. These additional tests load the NeMo ASR stack and run
the public operators in context. The commands below were exercised on
Linux with Python 3.13, CUDA 12.9 and two RTX 5090s. Start at the
vtc-bench root in an isolated environment with the [benchmark
dependencies](../../README.md#artifact-evaluation) installed. The
reference and VTC trees both come from the [Speech fork](https://github.com/vimarsh6739/Speech/tree/vtc).
The original source remote is `https://github.com/NVIDIA-NeMo/Speech.git`.

## Additional dependencies

Use the pinned checkout's ASR requirements. Keep the existing compiler
and PyTorch versions fixed. The Numba and CUDA packages are for the
independent warp-transducer checks, and ONNX is used for export tests.
These package versions are specific to the tested CUDA 12 environment.

```sh
git submodule update --init -- nemo-ref nemo-vtc
cd nemo-vtc
deps=$(mktemp -d)
python - "$deps" <<'PY'
import sys
import tomllib
from importlib.metadata import version
from pathlib import Path

out = Path(sys.argv[1])
project = tomllib.loads(Path("pyproject.toml").read_text())["project"]
packages = project["dependencies"] + project["optional-dependencies"]["asr"]
(out / "asr.txt").write_text("\n".join(packages) + "\n")
pins = ["torch", "triton", "numpy", "enzyme-ad", "vtc"]
(out / "constraints.txt").write_text("".join(f"{name}=={version(name)}\n" for name in pins))
PY
python -m pip install -c "$deps/constraints.txt" -r "$deps/asr.txt" \
    pytest==9.0.3 pytest-timeout==2.4.0 pytest-mock==3.17.0 parameterized==0.9.0 \
    numba==0.65.0 llvmlite==0.47.0 cuda-bindings==12.9.7 'numba-cuda[cu12]==0.30.0' \
    onnx==1.24.0 onnxruntime==1.32.0 onnxscript==0.7.2
```

## Test selection

Run from `nemo-vtc` with CUDA visible. The model tests use NeMo's own
fixture to obtain its 48 MB test archive on first use. Non-current-device
checks need two visible GPUs. The attention class includes a large
production batch and a separate fixture guarded by a 64 GiB device check.

```sh
export JAX_PLATFORMS=cpu TORCHINDUCTOR_COMPILE_THREADS=1
export TRITON_PTXAS_PATH="$CUDA_HOME/bin/ptxas"
asr=tests/collections/asr
production="$asr/turbo_transducer/test_rnnt_joint_fused_vocab_production_configs.py"
attention="$asr/test_packed_attention.py"
encoder="$asr/test_conformer_encoder.py::TestPackedConformerEncoderCuda"
python -m pytest -o addopts= -q -rs -m 'not pleasefixme' --timeout=1200 \
    "$asr/test_ctc_loss.py" "$asr/test_fast_subsampling.py" \
    "$asr/test_packed_depthwise_conv.py" "$asr/k2/test_rnnt_logprobs.py" \
    "$asr/turbo_transducer" --ignore="$production"
python -m pytest -o addopts= -q -rs -m 'not pleasefixme' --timeout=1200 \
    "${attention}::TestPackedRelPosAttentionKernel" \
    "${attention}::TestPackedRelPosAttentionDispatch"
python -m pytest -o addopts= -q -rs -m 'not pleasefixme' --timeout=900 \
    "${encoder}::test_matches_padded_outputs_and_gradients[rel_pos]" \
    "${encoder}::test_bf16_autocast_matches_padded_outputs_and_gradients[rel_pos]" \
    "${encoder}::test_rel_pos_attention_dropout_runs_through_the_kernel" \
    "${encoder}::test_convolutions_run_the_kernel_without_a_slot_layout"
python -m pytest -o addopts= -q -rs -m 'not pleasefixme' --timeout=1200 \
    --nightly "${production}::test_each_triton_config"
```

The last command runs the original fixed-tile correctness checks at
3,360 rows, 640 hidden channels and 1,025 classes. It compiles many
candidates and can take several minutes with a cold cache. It excludes
`test_triton_autotuning`. The original tests allow individual candidates
to exceed hardware resources and require at least one valid candidate
for each phase. To split the two primals, append
`-k "rnnt-atomic or rnnt-chunked"` or `-k "consistency-atomic or consistency-chunked"`.
To run a single case, select the exact parametrization, for
example `"${production}::test_each_triton_config[consistency-chunked-pruned]"`.

## Interpreting results

The [tracking document](TRACKING.md) explains the original CTC accuracy
discrepancy and the switch to FP64 for the production gradient at the
same tolerance. The frozen checkout is unchanged. The log-probability
collision regression is new in the fork. Use the separate reference
diagnostics in the [runner instructions](README.md#reference-diagnostics)
to reproduce both discrepancies and the longer FP32 RNN-T lattice
diagnostic. The fixed seed and CPU FP64 oracle are shared between the
two checkouts.
