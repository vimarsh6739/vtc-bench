"""Linear selection and permutation kernels, including inverse reuse."""

if __package__:
    from .contracts import autograd_case
else:
    from contracts import autograd_case


OPS = (
    "rot90",
    "roll_flat",
    "roll_last",
    "roll_single",
    "roll_multi",
    "channel_shuffle",
    "narrow_copy",
    "flipud",
    "flipud_strided",
)


def make(op, config, rand, generated):
    import flag_gems as fg
    import torch

    tail = config == "tail"
    shape = (67, 73) if tail else (512, 1024)
    name = op
    args = ()
    if op == "rot90":
        args = (1, (0, 1))
    if op.startswith("roll_"):
        name = "roll"
        if op == "roll_flat":
            args = (37,)
        elif op == "roll_last":
            shape = (1024, 1025) if tail else (1024, 1024)
            args = (37, -1)
        elif op == "roll_single":
            shape = (13, 37, 11) if tail else (32, 256, 64)
            args = (-19, 1)
        else:
            shape = (11, 37, 13) if tail else (32, 256, 64)
            args = ((5, -7), (0, 2))
    if op == "channel_shuffle":
        shape = (5, 12, 7, 11) if tail else (8, 64, 32, 32)
        args = (3 if tail else 8,)
    if op == "narrow_copy":
        shape = (17, 53, 11) if tail else (32, 256, 64)
        args = (1, 7, 29 if tail else 128)
    x = rand(*shape)
    if op == "flipud_strided":
        name = "flipud"
        x = x.t()
    forward = getattr(fg, name)
    oracle = getattr(torch, name)
    return autograd_case(
        {"x": x}, ("x",), lambda x: forward(x, *args), lambda x: oracle(x, *args)
    )
