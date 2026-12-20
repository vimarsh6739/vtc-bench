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
