"""Specialize the memory ABI of the two pinned, elementwise Liger SwiGLU kernels."""

import functools
import sys
import tempfile
from pathlib import Path

import torch
import triton
from jaxlib.mlir import ir
from jaxlib.triton import dialect as tt
from liger_kernel.ops import swiglu
from vtc import Const, Duplicated, DuplicatedNoNeed, autodiff

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ttir_passes import run_passes


def address(pointer, arguments):
    """Return a base argument and the SSA offsets/mapping on the path to it."""
    path = []
    while pointer not in arguments:
        op = pointer.owner
        if op.name not in ("tt.addptr", "tt.splat"):
            raise ValueError(f"Unexpected address producer {op.name}")
        path.append((op.name, tuple(op.operands[1:])))
        pointer = op.operands[0]
    return arguments.index(pointer), path


def specialize(module, mode):
    fn, = module.body.operations
    block, = fn.regions[0].blocks
    args = list(block.arguments)
    accesses = []
    ops = list(block.operations)
    barrier, = [op for op in ops if op.name == "gpu.barrier"]
    for op in ops:
        if isinstance(op, (tt.LoadOp, tt.StoreOp, tt.AtomicRMWOp)):
            base, offset = address(op.ptr, args)
            accesses.append((base, op, offset))
        elif op.name != "gpu.barrier" and not (
            op.name.startswith(("arith.", "math.")) or
            op.name in {"tt.addptr", "tt.splat", "tt.make_range", "tt.get_program_id", "tt.return"}
        ):
            raise ValueError(f"Unexpected operation {op.name}")

    # The launch uses Liger's own contiguous indexing, one program per row
    # (or row/tile pair). Each valid element has one writer. Check the primal
    # output is unused and all accesses use matching offsets and masks. These
    # checks alone cannot establish uniqueness for arbitrary kernels.
    expected = {0: ["tt.load"], 1: ["tt.atomic_rmw"], 2: ["tt.load"],
                3: ["tt.atomic_rmw"], 4: [], 5: ["tt.load", "tt.store"]}
    if len(args) not in (8, 9) or list(args[4].uses) or any(
        [op.name for idx, op, _ in accesses if idx == base] != names for base, names in expected.items()
    ):
        raise ValueError("Unexpected Liger reverse memory ABI")
    mask, path = accesses[0][1].mask, accesses[0][2]
    if any(offset != path or op.mask != mask for _, op, offset in accesses):
        raise ValueError("Each address must traverse the same tile under the same mask")

    access = {(idx, op.name): op for idx, op, _ in accesses}
    seed_load = access[5, "tt.load"]
    seed_clear = access[5, "tt.store"]
    if not ops.index(seed_clear) == ops.index(barrier) + 1 == ops.index(seed_load) + 2:
        raise ValueError("Expected a synchronized seed read followed by its clear")
    atomics = [access[b, "tt.atomic_rmw"] for b in (1, 3)]
    for op in atomics:
        if (int(op.atomic_rmw_op) != tt.RMWOp.FADD or int(op.sem) != tt.MemSemantic.RELAXED or
                list(op.result.uses) or ops.index(op) <= ops.index(seed_clear)):
            raise ValueError("Expected two final relaxed additions with unused results")

    seed_clear.erase()
    if mode != "donate":
        barrier.erase()  # All written buffers are disjoint from the reads.
    if mode in ("overwrite", "donate"):
        for op in atomics:
            tt.StoreOp(op.ptr, op.val, mask=op.mask, loc=op.location, ip=ir.InsertionPoint(op))
            op.erase()


@functools.lru_cache()
def compiled_backward(dtype, width, scale, device, mode):
    kernel = swiglu._swiglu_forward_kernel
    block, warps = swiglu.calculate_settings(width)
    if swiglu._should_tile(width):
        kernel = swiglu._swiglu_forward_kernel_tiled
        block, warps = swiglu._swiglu_tile_settings(width)

    # The CUDA allocations we accept have the same specialization as these
    # aligned dummy pointers. Only the specialization, not their data, is used.
    a, da, b, db, out, seed = [torch.empty(16, dtype=dtype, device=device) for _ in range(6)]

    launch = dict(BLOCK_SIZE=block, num_warps=warps, grid=(1,))
    if mode == "stable":
        from liger_sigmoid import stabilize_sigmoid
        from vtc._autodiff import _find_tt_func, _make_public

        primal = kernel.warmup(a, b, out, width, scale, width, **launch)
        generic = run_passes(primal.asm["ttir"], "strip-debuginfo", generic=True)
        stable = stabilize_sigmoid(generic)
        active = ["enzyme_dup", "enzyme_dup", "enzyme_dupnoneed"]
        active += ["enzyme_const"] * (3 if swiglu._should_tile(width) else 2)
        name = kernel.__name__
        wrap = f"enzyme-wrap{{infn={name} outfn=revdiffe{name} argTys={','.join(active)} mode=ReverseModeCombined}}"
        derivative = run_passes(stable, f"{wrap},canonicalize,remove-unnecessary-enzyme-ops,canonicalize")
        vjp_ir = "module {\n" + _make_public(_find_tt_func(derivative, "revdiffe" + name)) + "\n}"
        mode = "overwrite"
    else:
        if mode == "donate":
            da, db = a, b
        vjp = autodiff(kernel).warmup(Duplicated(a, da), Duplicated(b, db), DuplicatedNoNeed(out, seed),
                                     Const(width), Const(scale), width, **launch)
        vjp_ir = vjp.asm["ttir"]
    generic = run_passes(vjp_ir, "strip-debuginfo", generic=True)
    with ir.Context() as ctx:
        ctx.allow_unregistered_dialects = True
        tt.register_dialect(ctx)
        mod = ir.Module.parse(generic)
        specialize(mod, mode)
        canonical = run_passes(mod.operation.get_asm(print_generic_op_form=True), "canonicalize,cse")
    if canonical.count("tt.store ") != {"read_seed": 0, "overwrite": 2, "donate": 2}[mode]:
        raise ValueError("Unexpected memory writes after specialization")
    if ("gpu.barrier" in canonical) != (mode == "donate"):
        raise ValueError("Unexpected synchronization after specializing the writeback")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "liger_backward.ttir"
        path.write_text(canonical)
        # The ABI retains a pointer for the unused primal output.
        return triton.compile(str(path), options={"num_warps": warps}), block, out


def backward(a, b, seed, scale, mode):
    """Run on dense storage. 'donate' consumes both input buffers, once."""
    rows, width = a.shape
    seed = seed.contiguous().view_as(a)
    if a.device != b.device or a.device != seed.device or a.dtype != b.dtype or a.dtype != seed.dtype:
        raise ValueError("Expected matching device and dtype")
    if not a.is_contiguous() or not b.is_contiguous() or b.shape != a.shape:
        raise ValueError("Expected contiguous, equal-size Liger inputs")
    if any(t.data_ptr() % 16 for t in (a, b, seed)):
        raise ValueError("Expected 16-byte aligned inputs and cotangent")
    if mode == "donate":
        buffers = {t.untyped_storage().data_ptr() for t in (a, b, seed)}
        if len(buffers) != 3:
            raise ValueError("Input donation requires distinct storage for a, b and seed")
        da, db = a, b
    elif mode in ("overwrite", "stable"):
        da, db = torch.empty_like(a), torch.empty_like(b)
    elif mode == "read_seed":
        da, db = torch.zeros_like(a), torch.zeros_like(b)
    else:
        raise ValueError(f"Unknown pullback mode {mode}")

    executable, block, out = compiled_backward(a.dtype, width, scale, a.device, mode)
    grid = (rows, triton.cdiv(width, block), 1) if swiglu._should_tile(width) else (rows, 1, 1)
    # Liger specializes n_cols only in the one-program-per-row implementation.
    runtime_width = (width,) if swiglu._should_tile(width) else ()
    executable[grid](a, da, b, db, out, seed, width, scale, *runtime_width)
    if mode == "donate":
        torch.autograd.graph.increment_version((a, b))
    return da, db
