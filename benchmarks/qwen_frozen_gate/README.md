# Qwen3.5 LoRA with a frozen RMSNorm scale

The released Qwen3.5-0.8B model uses FLA gated RMSNorm at 18 Gated DeltaNet layers. During LoRA training, the activations and gates need gradients while the norm scale stays frozen. This benchmark runs the upstream Transformers model and PEFT update, changing only the FLA gate backward. It checks all adapter gradients and updates. [Model caller](https://github.com/huggingface/transformers/blob/v5.5.0/src/transformers/models/qwen3_5/modeling_qwen3_5.py#L389-L402) · [FLA kernel](https://github.com/fla-org/flash-linear-attention/blob/6511ea3ecf7c3b390b15391e670d5bdcb657d914/fla/modules/norm/fused_norm_gate.py#L35-L107)

Compile the upstream forward's TTIR VJP once. The VJP marks `y` as `enzyme_dupnoneed` and declares its outgoing shadow dead. The compiler checks that the primal pointer is unused and the incoming seed is read-only. The launcher borrows a contiguous, aligned cotangent disjoint from the saved activations and otherwise makes a copy. The fresh-output specialization requires dense, nonaliasing input gradients.

The compile step targets SM120 offline. The operator and the GSM8K and No Robots training runs use CUDA PyTorch, VTC’s default reverse pipeline and a Triton-enabled Enzyme-JAX wheel. The writeback specialization uses the wheel’s Python FFI and JAX MLIR bindings. Start in the repository root.

```sh
python -m pip install 'transformers==5.5.0' 'peft==0.18.1' 'accelerate==1.12.0' 'duckdb==1.4.2' einops matplotlib
git clone https://github.com/fla-org/flash-linear-attention /tmp/fla-qwen
git -C /tmp/fla-qwen checkout 6511ea3ecf7c3b390b15391e670d5bdcb657d914
export PYTHONPATH="/tmp/fla-qwen:${PYTHONPATH}"
hf download Qwen/Qwen3.5-0.8B --revision 2fc06364715b967f1860aea9cf38778875588b17 --local-dir /tmp/qwen35-weights
curl -fLsS https://raw.githubusercontent.com/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/train.jsonl -o /tmp/gsm8k-train.jsonl
curl -fLsS https://huggingface.co/datasets/HuggingFaceH4/no_robots/resolve/e6f9a4ac5c37faeb744ba9ecf0473184d7f8105b/data/train_sft-00000-of-00001.parquet -o /tmp/no-robots.parquet

cd benchmarks/qwen_frozen_gate
python compile_gate.py /tmp/fla-qwen/fla/modules/norm/fused_norm_gate.py /tmp/qwen35-ir/fresh.ttir
python train_step.py /tmp/qwen35-weights /tmp/gsm8k-train.jsonl /tmp/qwen35-ir/fresh.ttir /tmp/qwen35-step
python train_step.py /tmp/qwen35-weights /tmp/no-robots.parquet /tmp/qwen35-ir/fresh.ttir /tmp/qwen35-long
python benchmark.py --ttir /tmp/qwen35-ir/fresh.ttir --output /tmp/qwen35-gates.csv
python plot.py /tmp/qwen35-gates.csv /tmp/qwen35-step/steps.csv /tmp/qwen35-long/steps.csv /tmp/qwen35-gates.png
```

Read `gate-gradients.csv` for the local VJP checks and `quality.csv` for the full model. The runner records discrepancies in `run.json` under `quality_failures` and finishes collecting timings. On VTC a15ff5e the gate checks passed, but the generated AdamW update exceeded the 2.5% relative L2 threshold on both datasets, even with deterministic PyTorch algorithms enabled. Treat those training timings as diagnostic. [Archived measurements and controls](https://github.com/vimarsh6739/triton/tree/b6493689730d174614c16a14a6be97ede816466d/benchmarks/qwen_frozen_gate/results)
