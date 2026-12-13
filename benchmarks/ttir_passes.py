"""Run the custom TTIR schedules with the same Enzyme-JAX wheel as VTC."""

from enzyme_ad.jax import enzyme_call
from jax.interpreters.mlir import make_ir_context
from jaxlib.mlir import ir
from jaxlib.triton import dialect as tt


def run_passes(module, pipeline, *, generic=False):
    """Return standalone TTIR without location aliases, optionally in generic form."""
    _, result = enzyme_call.run_pass_pipeline([], module, pipeline)
    # Enzyme prints debug locations even after strip-debuginfo. Reprint through
    # MLIR so individual functions can be extracted and linked into new modules.
    with make_ir_context() as context:
        tt.register_dialect(context)
        return ir.Module.parse(result).operation.get_asm(print_generic_op_form=generic)
