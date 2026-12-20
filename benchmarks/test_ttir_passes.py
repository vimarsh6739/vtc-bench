"""Check the isolated optimizer patterns used in the TTIR benchmarks."""

from pathlib import Path
from string import Template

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


def test_no_need_omits_primal_store_but_consumes_seed():
    module = """
    tt.func @copy(%x: !tt.ptr<f32>, %out: !tt.ptr<f32>) {
      %a = tt.load %x : !tt.ptr<f32>
      tt.store %out, %a : !tt.ptr<f32>
      tt.return
    }
    """
    for activity in ("enzyme_dup", "enzyme_dupnoneed"):
        reverse = (f"enzyme-wrap{{infn=copy outfn=rev argTys=enzyme_dup,{activity} "
                   "mode=ReverseModeCombined},canonicalize,remove-unnecessary-enzyme-ops,canonicalize,cse")
        derivative = _find_tt_func(run_passes(module, reverse), "rev")
        assert ("tt.store %arg2," in derivative) == (activity == "enzyme_dup")
        assert "tt.load %arg3 " in derivative
        assert "gpu.barrier" in derivative
        assert "tt.store %arg3," in derivative
        assert "tt.atomic_rmw fadd" in derivative
