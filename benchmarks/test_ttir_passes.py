"""Check the isolated optimizer patterns used in the TTIR benchmarks."""

from pathlib import Path
from string import Template

import pytest
from vtc._autodiff import _find_tt_func

from ttir_passes import DETACH_SOFTMAX_SHIFT, run_passes


def test_detach_softmax_shift_before_ad():
    row = Path(__file__).parent / "ttir_study/centered/row.mlir.in"
    primal = Template(row.read_text()).substitute(tile=16)
    reverse = ("enzyme-wrap{infn=row outfn=derivative argTys=enzyme_active retTys=enzyme_active "
               "mode=ReverseModeCombined},canonicalize,remove-unnecessary-enzyme-ops,canonicalize,cse")
    baseline = run_passes(primal, reverse)
    detached = run_passes(primal, f"{DETACH_SOFTMAX_SHIFT},{reverse}")
    assert "enzyme.ignore_derivatives" not in detached
    assert detached.count('"tt.reduce"') < baseline.count('"tt.reduce"')


@pytest.mark.parametrize("activity", ["enzyme_dup", "enzyme_dupnoneed"])
@pytest.mark.parametrize("consume_seed", [True, False])
def test_primal_store_and_seed_clear_are_independent(activity, consume_seed):
    module = """
    tt.func @copy(%x: !tt.ptr<f32>, %out: !tt.ptr<f32>) {
      %a = tt.load %x : !tt.ptr<f32>
      tt.store %out, %a : !tt.ptr<f32>
      tt.return
    }
    """
    # Output argument 1 expands to primal and shadow arguments 2 and 3.
    shadow = "" if consume_seed else " dead-shadow-args=1"
    reverse = (f"enzyme-wrap{{infn=copy outfn=rev argTys=enzyme_dup,{activity} "
               f"mode=ReverseModeCombined{shadow}}},canonicalize,remove-unnecessary-enzyme-ops,canonicalize,cse")
    derivative = _find_tt_func(run_passes(module, reverse), "rev")
    assert ("tt.store %arg2," in derivative) == (activity == "enzyme_dup")
    assert "tt.load %arg3 " in derivative
    assert ("gpu.barrier" in derivative) == consume_seed
    assert ("tt.store %arg3," in derivative) == consume_seed
    assert "tt.atomic_rmw fadd" in derivative


@pytest.mark.parametrize("fresh", [False, True])
def test_dense_row_input_gradient(fresh):
    # Reversing this load contributes once per element. A caller-provided
    # accumulator still has to preserve the gradient already in memory.
    primal = """
    tt.func @row(%x: !tt.ptr<bf16>, %out: !tt.ptr<bf16>, %stride: i32) {
      %pid = tt.get_program_id x : i32
      %r = arith.extsi %pid : i32 to i64
      %s = arith.extsi %stride : i32 to i64
      %off = arith.muli %r, %s : i64
      %base = tt.addptr %x, %off : !tt.ptr<bf16>, i64
      %dest = tt.addptr %out, %off : !tt.ptr<bf16>, i64
      %xs = tt.splat %base : !tt.ptr<bf16> -> tensor<32x!tt.ptr<bf16>>
      %ys = tt.splat %dest : !tt.ptr<bf16> -> tensor<32x!tt.ptr<bf16>>
      %lane = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32>
      %px = tt.addptr %xs, %lane : tensor<32x!tt.ptr<bf16>>, tensor<32xi32>
      %py = tt.addptr %ys, %lane : tensor<32x!tt.ptr<bf16>>, tensor<32xi32>
      %v = tt.load %px : tensor<32x!tt.ptr<bf16>>
      tt.store %py, %v : tensor<32x!tt.ptr<bf16>>
      tt.return
    }
    """
    facts = " zeroed-args=1 width-args=4 row-width=32 column-tiles=1" if fresh else ""
    pipeline = ("enzyme-triton-opt,enzyme-wrap{infn=row outfn=rev argTys=enzyme_dup,enzyme_dupnoneed,enzyme_const "
                "mode=ReverseModeCombined dead-shadow-args=1},canonicalize,remove-unnecessary-enzyme-ops,"
                f"canonicalize,enzyme-triton-opt{{function=rev noalias-args=0{facts}}},lower-enzyme-triton")
    derivative = _find_tt_func(run_passes(primal, pipeline), "rev")
    assert derivative.count("tt.atomic_rmw") == int(not fresh)
    assert derivative.count("tt.store ") == int(fresh)
    assert derivative.count("tt.load ") == 1
