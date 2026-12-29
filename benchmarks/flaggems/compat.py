"""Host argument bindings for original kernels that expect wrapped tuples."""


def explicit_tuples(fn, kernel_name, *, positional=()):
    """Pass the original constant tuples to Triton as explicit constexpr.

    The frozen helpers read shape.value and strides.value. A plain tuple
    no longer has .value on the pinned Triton. Keep the original JIT
    kernels and launch them with these host metadata values wrapped.
    """
    import triton.language as tl
    from types import FunctionType

    kernel = fn.__globals__[kernel_name]
    jit = getattr(kernel, "jit_function", kernel)

    class ExplicitTuples:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                # put_backward supplies its shape and strides positionally.
                if positional:
                    args = tuple(
                        tl.constexpr(a) if jit.arg_names[i] in positional else a
                        for i, a in enumerate(args)
                    )
                kwargs = {
                    k: tl.constexpr(v) if isinstance(v, tuple) else v
                    for k, v in kwargs.items()
                }
                return jit[grid](*args, **kwargs)

            return launch

    env = {**fn.__globals__, kernel_name: ExplicitTuples()}
    return FunctionType(fn.__code__, env, fn.__name__, fn.__defaults__)
