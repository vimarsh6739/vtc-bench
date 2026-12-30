"""CPU-only checks of the runner's failure paths and source provenance."""

from pathlib import Path
import re
import subprocess
import sys

import pytest

from .benchmark import compare
from .cases import OPS
from .dispatch import manifest, verify_dispatch
from .measurement import verify_launches

HERE = Path(__file__).resolve().parent


def test_list_without_site_packages():
    names = subprocess.check_output(
        [sys.executable, "-S", "run-benchmark.py", "flaggems", "--list"],
        cwd=HERE.parents[1],
        text=True,
    ).splitlines()
    assert names == list(OPS)
    assert len(names) == len(set(names))
    assert set(names) == set(manifest())


def test_entries_refer_to_frozen_sources():
    import ast
    from .coverage import host_callbacks, source_rows

    sources = {
        f"{r['path'].removeprefix('src/flag_gems/')}:{r['line']}:{r['name']}"
        for r in source_rows()
    }
    owners = {}
    for entry in manifest().values():
        sha = entry["commit"]
        assert re.fullmatch("[0-9a-f]{40}", sha)
        assert set(entry["primal"].split("|")) <= sources
        for target in entry["handwritten"].split("|"):
            if not target.startswith("@"):
                assert target in sources
                continue
            assert target in host_callbacks()
            assert entry["phase"] == "forward_backward"
            file, line, name = target[1:].split(":")
            frozen = HERE.parents[1] / "flaggems-ref" / "src" / "flag_gems" / file
            if (HERE.parents[1] / "flaggems-ref" / ".git").exists():
                assert any(
                    isinstance(n, ast.FunctionDef)
                    and n.name == name
                    and n.lineno == int(line)
                    for n in ast.walk(ast.parse(frozen.read_text()))
                )
        owners.setdefault(sha, set()).add(tuple(entry["primal"].split("|")))
    # One change owns one kernel. Its isolated comparison can also
    # share a commit with the chain that first connects that kernel.
    isolated = {
        chain[0]: sha
        for sha, chains in owners.items()
        for chain in chains
        if len(chain) == 1
    }
    for sha, chains in owners.items():
        if len(chains) > 1:
            (only,) = (chain[0] for chain in chains if len(chain) == 1)
            for chain in chains:
                assert only in chain
                for stage in chain:
                    if stage != only:
                        assert isolated[stage] != sha


def launch(name):
    return {"kernel": name}


def test_dispatch_checks_both_arms_and_direction():
    glu = manifest()["glu"]
    row = dict(
        op="glu",
        arm="vtc",
        phase="backward",
        forward=[launch("glu_kernel_kernel_rank_2")],
        derivative=[launch("revdiffeglu_kernel_kernel_rank_1")],
    )
    verify_dispatch(glu, row)
    with pytest.raises(RuntimeError):
        verify_dispatch(glu, dict(row, arm="ref"))
    with pytest.raises(RuntimeError):
        verify_dispatch(glu, dict(row, derivative=[launch("revdiffeswiglu_kernel")]))
    with pytest.raises(RuntimeError):
        verify_dispatch(glu, dict(row, forward=[launch("swiglu_kernel")]))
    joint = dict(
        op="glu_jvp",
        arm="vtc",
        phase="forward_jvp",
        joint=[launch("fwddiffeglu_kernel_kernel_rank_2")],
    )
    verify_dispatch(manifest()["glu_jvp"], joint)
    with pytest.raises(RuntimeError):
        verify_dispatch(manifest()["glu_jvp"], dict(joint, joint=row["derivative"]))


def test_diagonal_product_is_one_backward_launch():
    op = "special_gammainc"
    entry = manifest()[op]
    kernel = "special_gammainc_func_kernel_rank_1"
    row = dict(
        op=op,
        arm="vtc",
        phase="backward",
        forward=[launch(kernel)],
        derivative=[launch("fwddiffe" + kernel)],
        diagonal_jvp=True,
    )
    verify_dispatch(entry, row)
    with pytest.raises(RuntimeError):
        verify_dispatch(entry, dict(row, arm="ref"))
    with pytest.raises(RuntimeError):
        verify_dispatch(entry, dict(row, diagonal_jvp=False))
    with pytest.raises(RuntimeError):
        verify_dispatch(manifest()["glu"], dict(row, op="glu"))
    old = dict(row, derivative=[launch("revdiffe" + kernel)])
    with pytest.raises(RuntimeError):
        verify_dispatch(entry, old)
    del old["diagonal_jvp"]
    verify_dispatch(entry, old)  # Archived combined-reverse measurements.


def test_missing_or_extra_kernel_is_fatal():
    with pytest.raises(RuntimeError):
        verify_launches([], 1, True)
    with pytest.raises(RuntimeError):
        verify_launches([launch("revdiffex"), launch("handwritten")], 1, True)
    with pytest.raises(RuntimeError):
        verify_launches([launch("revdiffex")], 1, False)


def test_ratios_use_only_matching_scopes_and_inputs():
    keys = "op phase config dtype seed inputs shapes active types device software"
    base = dict.fromkeys(keys.split(), "same")
    reference = dict(base, runs_us={"backward": [1, 2, 4]})
    generated = dict(base, runs_us={"backward": [8, 4, 2], "kernel": [1]})
    assert compare(reference, generated) == {"backward": 2.0}
    with pytest.raises(RuntimeError, match="timing_mode"):
        compare(reference, dict(generated, timing_mode="eager_gpu_sum"))
    for key in base:
        with pytest.raises(RuntimeError, match=key):
            compare(reference, dict(generated, **{key: "other"}))


def test_every_source_has_a_current_decision():
    from .coverage import join, read, render

    rows = list(join())
    assert len(rows) == len(read("sources.csv")) + len(read("emitted.csv"))
    assert render(rows) == (HERE / "coverage.csv").read_text()
    actual = {r["definition"] for r in rows if r["status"] == "validated"}
    expected = {p for entry in manifest().values() for p in entry["primal"].split("|")}
    assert actual == expected
    reports = read("blockers.csv")
    assert all(all(r.values()) for r in reports)
    assert {r["definition"] for r in reports} == {
        r["definition"] for r in rows if r["status"] == "blocked"
    }
    for row in rows:
        if row["status"] in {"validated", "candidate", "blocked"}:
            assert row["counterparts"]
        if row["status"] in {"validated", "comparator"}:
            assert row["cases"]
        else:
            assert row["blocker"]


def test_precision_selection_respects_explicit_requests():
    from .benchmark import select_dtypes

    ops = ["log", "scaled_softmax"]
    assert select_dtypes(ops, None) == ({"log": "fp32", "scaled_softmax": "fp16"}, {})
    assert select_dtypes(ops, "bf16") == ({"log": "bf16", "scaled_softmax": "bf16"}, {})
    selected, skipped = select_dtypes(ops, "fp32")
    assert selected == {"log": "fp32"} and "scaled_softmax" in skipped


def test_linear_transpose_requires_replay_then_both_pullbacks():
    row = dict(
        op="linear_transpose",
        phase="backward",
        arm="vtc",
        forward=[launch("linear_transpose_kernel"), launch("linear_kernel")],
        recomputation=[launch("linear_transpose_kernel")],
        derivative=[
            launch("revdiffelinear_kernel"),
            launch("revdiffelinear_transpose_kernel"),
        ],
    )
    entry = manifest()[row["op"]]
    verify_dispatch(entry, row)
    with pytest.raises(RuntimeError):
        verify_dispatch(entry, dict(row, derivative=row["derivative"][::-1]))
    hand = dict(
        row,
        arm="ref",
        recomputation=[],
        derivative=[launch("mm_kernel_general")] * 2
        + [launch("sum_dim_kernel_non_inner")],
    )
    verify_dispatch(entry, hand)
    with pytest.raises(RuntimeError):
        verify_dispatch(entry, dict(hand, derivative=hand["derivative"][:-1]))


def test_precision_does_not_change_the_claimed_kernel():
    from .benchmark import select_dtypes

    cases = [
        "linear",
        "linear_gemv",
        "ger_complex",
        "cross_complex_unpacked",
        "mul_complex_runtime",
        "hopper_mul_plane",
    ]
    ok, skipped = select_dtypes(cases, "fp16")
    assert ok == {"linear": "fp16"} and set(skipped) == set(cases[1:])
    assert select_dtypes(cases, None) == (dict.fromkeys(cases, "fp32"), {})


def test_cross_product_order_and_multiplicity():
    case = manifest()["cross_complex_broadcast"]
    expected = [s.rsplit(":", 1)[-1] for s in case["handwritten"].split("|")]
    primal = case["primal"].rsplit(":", 1)[-1]
    row = dict(
        phase="backward",
        op=case["op"],
        arm="ref",
        forward=[launch(primal)],
        derivative=list(map(launch, expected)),
    )
    verify_dispatch(case, row)
    for wrong in (expected[:-1], list(reversed(expected))):
        with pytest.raises(RuntimeError):
            verify_dispatch(case, dict(row, derivative=list(map(launch, wrong))))


def test_generated_postprocessing_must_match_declared_sequence():
    from .measurement import separate_postprocess

    ad = launch("revdiffemul_broadcast_2d_kernel")
    sums = ("sum_dim_kernel_inner", "sum_dim_kernel_non_inner")
    post = list(map(launch, sums))
    assert separate_postprocess([ad, *post], sums) == ([ad], post)
    with pytest.raises(RuntimeError):
        separate_postprocess([ad, *post[::-1]], sums)
    with pytest.raises(RuntimeError):
        separate_postprocess([ad, *post[:-1]], sums)


def test_nonfinite_launch_constants_are_valid_json():
    import json
    from .measurement import scalar_metadata

    values = scalar_metadata(
        (1, False, 0.125, float("inf"), -float("inf"), float("nan"), object())
    )
    assert json.loads(json.dumps(values, allow_nan=False)) == [
        1,
        False,
        0.125,
        "inf",
        "-inf",
        "nan",
    ]


def test_scale_must_match_when_comparing_scaled_cotangents():
    keys = "op phase config dtype seed inputs shapes active types device software"
    arm = dict.fromkeys(keys.split(), "same")
    with pytest.raises(RuntimeError, match="cotangent_scale"):
        compare(dict(arm, cotangent_scale=1), dict(arm, cotangent_scale=32))


def test_autograd_excludes_passive_statistics():
    from .contracts import autograd_case
    import torch

    x = torch.tensor([1.0, 2.0])

    def forward(x):
        return x.square(), x.detach().mean()

    case = autograd_case({"x": x}, ("x",), forward, forward)
    ys = case.forward(x)
    (dx,) = case.backward((x,), ys, (torch.tensor([-1.0, 2.0]),))
    torch.testing.assert_close(dx, torch.tensor([-2.0, 8.0]))


def test_inference_and_training_precision_routes():
    from .benchmark import select_dtypes

    ops = ["cudnn_bn_eval", "cudnn_bn_eval_double"]
    assert select_dtypes(ops, None) == (dict(zip(ops, ("fp32", "fp64"))), {})
    assert select_dtypes(ops, "fp64")[0] == {ops[1]: "fp64"}
    assert select_dtypes(ops, "bf16")[0] == {}


def test_staged_put_requires_bfloat():
    from .benchmark import select_dtypes

    ops = ["put_add", "put_bfloat"]
    assert select_dtypes(ops, None)[0] == {"put_add": "fp32", "put_bfloat": "bf16"}
    assert select_dtypes(ops, "bf16")[0] == {"put_bfloat": "bf16"}
    assert select_dtypes(ops, "fp16")[0] == {"put_add": "fp16"}


def test_sinc_comparison_excludes_inaccurate_reference():
    from .benchmark import select_dtypes

    for precision in ("fp16", "bf16"):
        active, skipped = select_dtypes(["sinc"], precision)
        assert not active and "precision_issues" in skipped["sinc"]


def test_precision_casts_are_accounted_for():
    from .measurement import separate_preprocess

    convert = launch("_copy_kernel_kernel_rank_2")
    rev = launch("revdiffeasinh_func_kernel_rank_1")
    expected = (convert["kernel"],) * 2
    assert separate_preprocess([convert, convert, rev], expected) == (
        [convert, convert],
        [rev],
    )
    with pytest.raises(RuntimeError):
        separate_preprocess([convert, rev], expected)


def test_reference_failure_is_specific_to_precision_and_shape():
    from .benchmark import select_dtypes

    name = "bce_logits_both"
    assert select_dtypes([name], "bf16", "tail")[0] == {}
    assert select_dtypes([name], "bf16", "dense")[0] == {name: "bf16"}
    assert select_dtypes([name], "fp16", "tail")[0] == {name: "fp16"}


def test_discrete_outputs_require_exact_values_and_dtype():
    import torch
    from .measurement import check

    want = torch.tensor([2**55, 0], dtype=torch.int64)
    target = {"y1": want}
    assert check(target, target, torch.float16)["y1"]["max_abs"] == 0
    for wrong in (want + torch.tensor([1, 0]), want.double(), want.unsqueeze(0)):
        with pytest.raises(AssertionError, match="discrete output"):
            check({"y1": wrong}, target, torch.float16)


def test_grouped_and_repeated_operator_flags():
    names = subprocess.check_output(
        [
            sys.executable,
            "-S",
            "run-benchmark.py",
            "flaggems",
            "--op",
            "min",
            "max",
            "--op",
            "max",
            "sort_bitonic",
            "--list",
        ],
        cwd=HERE.parents[1],
        text=True,
    ).splitlines()
    assert names == ["min", "max", "sort_bitonic"]


def test_complete_cuda_trials():
    from types import SimpleNamespace
    from .measurement import complete_trials

    def capture(*sequences):
        stream = iter(sequences)

        def take():
            sequence = next(stream)
            return [SimpleNamespace(name=n) for n in sequence], sequence

        return take

    discarded = []
    runs = list(
        complete_trials(
            capture("", "ababa", "ababab", "ababab", "ababab"), 3, discarded
        )
    )
    assert [r[2] for r in runs] == ["ababab"] * 3
    assert discarded == [dict(attempt=1, events=0), dict(attempt=2, events=5)]
    with pytest.raises(RuntimeError, match="Incomplete"):
        list(complete_trials(capture(*[""] * 6), 3, []))
    for changed in ("aaa", "ababba", "bababa"):
        with pytest.raises(RuntimeError, match="launches differ"):
            list(complete_trials(capture("ababab", changed), 3, []))


def test_isolate_large_sort_and_tuned_hopper_workers():
    from . import benchmark

    assert benchmark.isolate_worker("embedding_renorm_flags", "dense")
    assert not benchmark.isolate_worker("embedding_renorm_flags", "tail")
    assert not benchmark.isolate_worker("embedding_renorm_row", "dense")
    assert not benchmark.isolate_worker("swiglu", "tail")
    for op in benchmark.HOPPER_CONFIGS:
        assert benchmark.isolate_worker(op, "dense")
        assert benchmark.isolate_worker(op, "tail")


def test_retry_only_an_incomplete_trace(monkeypatch):
    from unittest.mock import MagicMock
    from . import benchmark

    first, retry = MagicMock(), MagicMock()
    first.submit.return_value.result.side_effect = benchmark.IncompleteTrace(
        "truncated"
    )
    monkeypatch.setattr(benchmark, "worker", lambda: retry)
    fresh = retry.__enter__.return_value
    fresh.submit.return_value.result.return_value = {"runs_us": [3, 4, 5]}
    result = benchmark.run_case(first, "case", "vtc", None)
    assert result == {"runs_us": [3, 4, 5], "discarded_worker": "truncated"}
    first.submit.return_value.result.side_effect = RuntimeError("unexpected launch")
    with pytest.raises(RuntimeError, match="unexpected launch"):
        benchmark.run_case(first, "case", "vtc", None)
    fresh.submit.assert_called_once()
    fresh.submit.return_value.result.side_effect = benchmark.IncompleteTrace("again")
    first.submit.return_value.result.side_effect = benchmark.IncompleteTrace(
        "truncated"
    )
    with pytest.raises(benchmark.IncompleteTrace, match="again"):
        benchmark.run_case(first, "case", "vtc", None)


def test_unique_case_builders():
    import ast

    for path in HERE.glob("*.py"):
        names = [
            node.name
            for node in ast.parse(path.read_text()).body
            if isinstance(node, (ast.FunctionDef, ast.ClassDef))
        ]
        assert len(names) == len(set(names)), path


def test_scatter_initialization_and_residue_count():
    row = dict(
        op="transpose2d_scatter",
        arm="vtc",
        phase="backward",
        forward=[
            launch("_conv_transpose2d_scatter_init_kernel"),
            launch("_conv_transpose2d_scatter_no_overlap_kernel"),
        ],
        derivative=[launch("revdiffe_conv_transpose2d_scatter_no_overlap_kernel")],
    )
    verify_dispatch(manifest()[row["op"]], row)
    with pytest.raises(RuntimeError):
        verify_dispatch(manifest()[row["op"]], dict(row, forward=row["forward"][1:]))
    tiled = "_conv_transpose2d_residue_static_kernel"
    row.update(
        op="transpose2d_static",
        forward=[launch(tiled)] * 4,
        derivative=[launch("revdiffe" + tiled)] * 4,
    )
    verify_dispatch(manifest()[row["op"]], row)
    with pytest.raises(RuntimeError):
        verify_dispatch(manifest()[row["op"]], dict(row, forward=row["forward"][1:]))


@pytest.mark.parametrize("vendor, conversions", [("nvidia", 0), ("other", 4)])
def test_static_transpose2d_only_counts_actual_casts(monkeypatch, vendor, conversions):
    from types import SimpleNamespace

    import torch

    from .convolutions import _transpose2d

    device = SimpleNamespace(vendor_name=vendor)
    runtime = SimpleNamespace(device=device)
    monkeypatch.setitem(sys.modules, "flag_gems", SimpleNamespace(runtime=runtime))
    case = _transpose2d("transpose2d_static", "tail", torch.empty, True)
    cast = ("_copy_value_kernel_rank_1",)
    assert case.preprocess == conversions * cast
    assert case.postprocess == 3 * cast
    assert case.generated_launches == 4
    assert case.handwritten_launches == 2


def test_matrix_exp_replay_includes_integer_schedule():
    entry = manifest()["matrix_exp_staged"]
    primals = [launch(k.rsplit(":", 1)[1]) for k in entry["primal"].split("|")]
    schedule = [launch("_matrix_exp_norm_kernel"), *primals]
    row = dict(
        op=entry["op"],
        arm="vtc",
        phase="backward",
        forward=schedule,
        recomputation=schedule,
        derivative=[launch("revdiffe" + p["kernel"]) for p in reversed(primals)],
    )
    verify_dispatch(entry, row)
    with pytest.raises(RuntimeError):
        verify_dispatch(entry, dict(row, recomputation=primals))
    with pytest.raises(RuntimeError):
        verify_dispatch(entry, dict(row, derivative=row["derivative"][1:]))


def test_packed_step_accounting():
    entry = manifest()["rnn_tanh_packed_vector_ragged"]
    name = "rnn_tanh_packed_forward_step_vector_kernel"
    row = dict(
        op=entry["op"],
        arm="vtc",
        phase="backward",
        forward=[launch("rnn_tanh_copy_3d_kernel")] + [launch(name)] * 3,
        derivative=[launch("revdiffe" + name)] * 3,
    )
    verify_dispatch(entry, row)
    with pytest.raises(RuntimeError):
        verify_dispatch(entry, dict(row, forward=row["forward"][1:]))
    with pytest.raises(RuntimeError):
        verify_dispatch(entry, dict(row, derivative=row["derivative"][1:]))


def test_joint_vjp_requires_primal_and_generated_launch_order():
    entry = manifest()["cudnn_ctc"]
    first, second = [s.rsplit(":", 1)[-1] for s in entry["primal"].split("|")]
    hand = [s.rsplit(":", 1)[-1] for s in entry["handwritten"].split("|")]
    for arm, order in [
        ("ref", [first, second, *hand]),
        ("vtc", [first, "revdiffe" + second, "revdiffe" + first]),
    ]:
        row = dict(
            op="cudnn_ctc",
            phase="forward_backward",
            arm=arm,
            joint=[launch(n) for n in order],
        )
        verify_dispatch(entry, row)
        with pytest.raises(RuntimeError):
            verify_dispatch(entry, dict(row, joint=row["joint"][1:]))
        with pytest.raises(RuntimeError):
            verify_dispatch(entry, dict(row, joint=row["joint"][::-1]))


def test_flash_packed_setup_and_split_provenance():
    entry = manifest()["flash_packed_separate"]
    dense = launch("flash_fwd_kernel")
    manual = [launch(s.rsplit(":", 1)[-1]) for s in entry["handwritten"].split("|")]
    row = dict(
        op=entry["op"],
        phase="backward",
        arm="ref",
        forward=[dense, dense],
        derivative=manual,
    )
    verify_dispatch(entry, row)
    for change in [dict(forward=[dense]), dict(derivative=manual[::-1])]:
        with pytest.raises(RuntimeError):
            verify_dispatch(entry, dict(row, **change))
    entry = manifest()["flash_split"]
    stages = [k.rsplit(":", 1)[-1] for k in entry["primal"].split("|")]
    row = dict(
        op=entry["op"],
        phase="backward",
        arm="vtc",
        forward=[launch(n) for n in stages],
        recomputation=[launch(stages[0])],
        derivative=[launch("revdiffe" + n) for n in stages[::-1]],
    )
    verify_dispatch(entry, row)
    for change in [dict(recomputation=[]), dict(derivative=row["derivative"][::-1])]:
        with pytest.raises(RuntimeError):
            verify_dispatch(entry, dict(row, **change))


def test_nvidia_gelu_precision_diagnostic():
    from .benchmark import select_dtypes

    for dtype in ("fp16", "bf16"):
        available, skipped = select_dtypes(
            ["nvidia_gelu", "nvidia_gelu_tanh", "gelu"], dtype
        )
        assert available == {"nvidia_gelu_tanh": dtype, "gelu": dtype}
        assert "erf" in skipped["nvidia_gelu"]


def test_joint_alias_no_missing_or_extra_launch():
    entry = manifest()["sub_ts"]
    row = dict(
        op="sub_ts",
        phase="forward_backward",
        arm="ref",
        joint=[launch("sub_func_tensor_scalar_kernel_rank_1")],
    )
    verify_dispatch(entry, row)
    with pytest.raises(RuntimeError):
        verify_dispatch(entry, dict(row, joint=[]))
    with pytest.raises(RuntimeError):
        verify_dispatch(entry, dict(row, joint=row["joint"] + [launch("extra")]))


def test_registered_primitives_must_follow_the_original_node():
    entry = manifest()["lerp_tensor"]
    kernels = [launch(k.split(":")[-1]) for k in entry["handwritten"].split("|")]
    row = dict(
        op="lerp_tensor",
        phase="backward",
        arm="ref",
        software={"flaggems_ops": ["mul", "sub", "rsub", "rsub_scalar"]},
        forward=[launch("lerp_tensor_kernel_kernel_rank_1")],
        derivative=kernels,
    )
    verify_dispatch(entry, row)
    with pytest.raises(RuntimeError):
        verify_dispatch(entry, dict(row, derivative=kernels[::-1]))


def test_preserve_byte_mask_output():
    import torch
    from .measurement import check

    expected = {"mask": torch.tensor([1, 0, 1], dtype=torch.uint8)}
    check(expected, expected, torch.float32)
    for replacement in (
        expected["mask"].bool(),
        torch.tensor([1, 1, 1], dtype=torch.uint8),
    ):
        with pytest.raises(AssertionError, match="Wrong discrete output"):
            check({"mask": replacement}, expected, torch.float32)


def test_multi_margin_reference_uses_ordered_stores():
    row = dict(
        op="multi_margin",
        arm="ref",
        phase="backward",
        forward=[dict(kernel="_multi_margin_loss_kernel")],
        derivative=[dict(kernel="_multi_margin_loss_backward_kernel", warps=1)],
    )
    entry = manifest()["multi_margin"]
    verify_dispatch(entry, row)
    row["derivative"][0]["warps"] = 4
    with pytest.raises(RuntimeError, match="one warp"):
        verify_dispatch(entry, row)


def test_wide_logsumexp_precision():
    from .benchmark import select_dtypes

    for config in ("tail", "dense"):
        for dtype in ("fp16", "bf16"):
            available, skipped = select_dtypes(
                ["logsumexp_wide", "logsumexp"], dtype, config
            )
            assert available == {"logsumexp": dtype}
            assert "precision_issues.py" in skipped["logsumexp_wide"]
        assert select_dtypes(["logsumexp_wide"], None, config) == (
            {"logsumexp_wide": "fp32"},
            {},
        )


def test_validation_snapshot():
    import csv
    from .benchmark import select_dtypes

    with (HERE / "validation.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    # Snapshot records are tied to an operator and its default dtype.
    active, _ = select_dtypes(OPS, None)
    assert len(rows) == len(active) == len({r["op"] for r in rows})
    entries = manifest()
    for r in rows:
        assert active[r["op"]] == r["dtype"]
        assert r["vtc_checkout"] in ("clean", "precommit")
        assert re.fullmatch("[0-9a-f]{64}", r["inputs_sha256"])
        phase = entries[r["op"]]["phase"]
        assert r["scope"] in (
            ("single", "multiple") if phase == "backward" else (phase,)
        )
        l2, linf = {
            "fp64": (1e-11, 1e-10),
            "fp32": (3e-6, 1e-5),
            "fp16": (0.002, 0.005),
            "bf16": (0.008, 0.016),
        }[r["dtype"]]
        for arm in ("ref", "vtc"):
            assert 0 <= float(r[arm + "_l2"]) <= l2
            assert 0 <= float(r[arm + "_linf"]) <= linf


def test_kernel_only_ignores_setup_and_checks_launch_multiplicity():
    from types import SimpleNamespace
    from .measurement import kernel_trial, launch_indices

    def event(x):
        return SimpleNamespace(time_range=SimpleNamespace(elapsed_us=lambda: x))

    pattern = ["init", "copy", "adj", "memset", "adj", "cast"]
    launches = [launch(name) for name in ("copy", "adj", "adj", "cast")]
    indices = launch_indices(pattern, launches)
    assert indices == [1, 2, 4, 5]
    steps = [
        list(map(event, (1000, 100, x, 1000, y, 100)))
        for x, y in [(1, 9), (2, 2), (9, 1)]
    ]
    # The median sum differs from the sum of medians.
    assert kernel_trial(steps, indices[1:-1]) == (10, [2, 2])
    for bad in (pattern[:-1], pattern + ["adj"], list(reversed(pattern))):
        with pytest.raises(RuntimeError, match="Expected Triton"):
            launch_indices(bad, launches)
    for invalid in (0, -1, float("inf"), float("nan")):
        with pytest.raises(RuntimeError, match="Invalid Triton"):
            kernel_trial([[event(invalid)]], [0])


def test_kernel_only_requires_matching_scopes():
    keys = "op config dtype seed inputs shapes active types device software"
    base = dict.fromkeys(keys.split(), "same")
    for phase in ("backward", "forward_backward", "forward_jvp"):
        scope = phase + "_kernels"
        ref = dict(base, phase=phase, kernel_only=True, runs_us={scope: [1, 2, 3]})
        assert compare(ref, dict(ref, runs_us={scope: [1, 1, 2]})) == {scope: 0.5}
        with pytest.raises(RuntimeError, match="kernel_only"):
            compare(ref, dict(ref, kernel_only=False))
        with pytest.raises(RuntimeError, match="timing scope"):
            compare(ref, dict(ref, runs_us={phase: [1, 2, 3]}))


def test_graph_capture_excludes_interleaved_logsumexp(monkeypatch):
    import importlib
    from types import SimpleNamespace
    import torch

    from .reductions import make

    module = SimpleNamespace(logsumexp=torch.logsumexp, logsumexp_vtc=torch.logsumexp)
    monkeypatch.setattr(importlib, "import_module", lambda name: module)
    for profile in ("tail", "dense"):
        for generated in (False, True):
            assert not make(
                "logsumexp_multi", profile, torch.empty, generated
            ).capture_graph
            assert make("logsumexp", profile, torch.empty, generated).capture_graph
