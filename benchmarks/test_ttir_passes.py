"""Check the isolated optimizer patterns used in the TTIR benchmarks."""

from pathlib import Path
from string import Template

from ttir_passes import DETACH_SOFTMAX_SHIFT, discard_output, run_passes


def test_detach_softmax_shift_before_ad():
    row = Path(__file__).parent / "ttir_study/centered/row.mlir.in"
    primal = Template(row.read_text()).substitute(tile=16)
    reverse = ("enzyme-wrap{infn=row outfn=derivative argTys=enzyme_active retTys=enzyme_active "
               "mode=ReverseModeCombined},canonicalize,remove-unnecessary-enzyme-ops,canonicalize,cse")
    baseline = run_passes(primal, reverse)
    detached = run_passes(primal, f"{DETACH_SOFTMAX_SHIFT},{reverse}")
    assert "enzyme.ignore_derivatives" not in detached
    assert detached.count('"tt.reduce"') < baseline.count('"tt.reduce"')


def test_discard_preserves_seed_clear_and_unrelated_sum():
    module = """
    tt.func @rev(%out: !tt.ptr<f32>, %seed: !tt.ptr<f32>, %x: tensor<4xf32>) -> tensor<4xf32> {
      %a = tt.expand_dims %x {axis = 1 : i32} : tensor<4xf32> -> tensor<4x1xf32>
      %b = "tt.reduce"(%a) <{axis = 1 : i32}> ({
      ^bb0(%l: f32, %r: f32):
        %sum = arith.addf %l, %r : f32
        tt.reduce.return %sum : f32
      }) : (tensor<4x1xf32>) -> tensor<4xf32>
      %zero = arith.constant 0.0 : f32
      tt.store %out, %zero : !tt.ptr<f32>
      tt.store %seed, %zero : !tt.ptr<f32>
      tt.return %b : tensor<4xf32>
    }
    """
    result = run_passes(module, discard_output("rev", 0))
    assert result.count("tt.store ") == 1
    assert "tt.store %arg1," in result
    assert '"tt.reduce"' in result
