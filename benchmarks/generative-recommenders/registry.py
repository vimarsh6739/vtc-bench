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
    "concat": Op("concat_2D_jagged", ("split_2D_jagged",), ("default", "replace", "dense")),
    "concat-prefix": Op(
        "concat_2D_jagged_jagged_w_prefix", ("split_2D_jagged_jagged_w_prefix",), ("default",)
    ),
    "concat-multi": Op(
        "concat_2D_jagged_multirow", ("split_2D_jagged_multirow",), ("default", "replace", "dense")
    ),
    "concat-prefix-multi": Op(
        "concat_2D_jagged_jagged_w_prefix_multirow",
        ("split_2D_jagged_jagged_w_prefix_multirow",),
        ("default",),
    ),
    "concat-lb": Op(
        "_concat_2D_jagged_jagged_lb_fwd",
        ("_concat_2D_jagged_jagged_lb_bwd",),
        ("default", "replace", "tile-search"),
    ),
}
