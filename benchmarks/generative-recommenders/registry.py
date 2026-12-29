"""One entry per primal definition. Variants select different inputs/flags."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Op:
    primal: str
    backward: tuple[str, ...]
    configs: tuple[str, ...] = ("default",)
    # A single reference launch can also return an identity by alias.
    single: bool = True


OPS = {
    "jagged-reverse": Op("_jagged_reverse_kernel", ("_jagged_reverse_kernel",), ("default", "padded")),
    "broadcast-add": Op("jagged_dense_broadcast_add_kernel", ("jagged_reduce_sum",)),
}
