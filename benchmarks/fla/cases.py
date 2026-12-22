"""Use the frozen FLA registry for both implementations."""

import sys
from importlib import import_module
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for checkout in ("fla-ref", "fla-vtc"):
    if not (ROOT / checkout / "fla" / "__init__.py").is_file():
        raise SystemExit(f"Missing {checkout}. Run git submodule update --init --recursive")

sys.path.insert(0, str(ROOT / "fla-ref/benchmarks/ops"))
registry = import_module("registry")


def training_ops():
    ops = {}
    for name in registry.list_ops():
        config = registry.get_op(name)
        if config.skip_backward or name.startswith("naive_"):
            continue
        # These paths use external FlashAttention or the PyTorch recurrence.
        if name in {"flash_attn", "parallel_nsa_windowed", "chunk_momentum_delta"}:
            continue
        ops[name] = config

    # FLA benchmarks these modules separately from its attention operators.
    x = registry.TensorSpec(registry.shape_BTHD)
    weight = registry.TensorSpec(registry.shape_D)

    def module(name, path, **inputs):
        ops[name] = registry.OpConfig(name, "fla.modules." + path, inputs, output_is_tuple=False)

    module("l2norm", "norm.l2norm", x=x)
    for name in ("layer_norm", "rms_norm"):
        module(name, "norm.layernorm", x=x, weight=weight, bias=weight)
    for name in ("sigmoid", "logsigmoid", "elu_p1", "swish"):
        module(name, "activations", x=x)
    for name in ("swiglu", "sigmoidglu"):
        module(name, "activations", x=x, y=x)
    module("token_shift", "token_shift", x=registry.TensorSpec(registry.shape_BTD))
    return ops


OPS = training_ops()


def shape_for(config):
    shapes = config.default_shapes or registry.SHAPE_CONFIGS
    # Prefer the compact shared shape. Specialized ops provide their own dimensions.
    return shapes.get("B8_T1024_H8_D64", next(iter(shapes.values())))


def make_inputs(config):
    import torch

    torch.manual_seed(0)
    inputs = registry.generate_inputs(config, **shape_for(config))
    # Follow FLA's tests for recurrences that can overflow with unscaled random vectors.
    with torch.no_grad():
        if config.name in {"chunk_delta_rule", "chunk_ttt"}:
            for key in ("q", "k"):
                inputs[key].copy_(torch.nn.functional.normalize(inputs[key], dim=-1))
        if config.name == "chunk_dplr_delta_rule":
            inputs["a"].copy_(torch.nn.functional.normalize(inputs["a"], dim=-1))
            inputs["b"].copy_(-inputs["a"])
    return inputs
