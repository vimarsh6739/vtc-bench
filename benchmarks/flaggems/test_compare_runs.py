"""Ensure faster timings correspond to the same validated workloads."""

from copy import deepcopy

import pytest

from .compare_runs import compare_runs


def report(version, hand, generated):
    def arm(which, time, names):
        return dict(
            op="glu_jvp",
            arm=which,
            commit=version if which == "vtc" else "frozen",
            dirty=False,
            phase="forward_jvp",
            dtype="fp32",
            seed=42,
            config="dense",
            inputs="same",
            active=["x"],
            shapes={"x": [16]},
            types={"y": "torch.float32"},
            device={"uuid": "gpu"},
            software={"triton": "3.9", "vtc": version, "compiler": version},
            timing_mode="cuda_graph",
            kernel_only=True,
            replays=31,
            joint=[dict(kernel=name) for name in names],
            errors={"y": {"l2": 0.0, "linf": 0.0}},
            event_indices=list(range(1, 1 + len(names))),
            events=["memset"] + names,
            launch_runs_us=[[time / len(names)] * len(names) for _ in range(3)],
            runs_us={"forward_jvp_kernels": [time] * 3},
        )

    return dict(
        skipped={},
        results={
            "glu_jvp": dict(
                ref=arm("ref", hand, ["glu_kernel_kernel_rank_2", "_glu_jvp_kernel"]),
                vtc=arm("vtc", generated, ["fwddiffeglu_kernel_kernel_rank_2"]),
                vtc_over_ref={"forward_jvp_kernels": generated / hand},
            )
        },
    )


def test_speedup_uses_vtc_times_across_builds():
    # Handwritten time can change independently, for example through autotuning.
    before = [report("old", 8, 6), report("old", 4, 10)]
    after = [report("new", 2, 4)]
    (row,) = compare_runs(before, after)
    assert row["scope"] == "forward_jvp"
    assert row["vtc_speedup"] == 2 and row["saved_us"] == 4
    assert row["before_hand_us"] == 6 and row["after_hand_us"] == 2


@pytest.mark.parametrize("field", ["inputs", "device", "replays", "shapes"])
def test_reject_incomparable_workloads(field):
    before = report("old", 8, 6)
    after = deepcopy(before)
    for arm in ("ref", "vtc"):
        after["results"]["glu_jvp"][arm][field] = "different"
    with pytest.raises(ValueError, match="Mismatched workloads"):
        compare_runs([before], [after])


def test_reject_invalid_timing_reports():
    before = report("old", 8, 6)
    after = report("new", 6, 2)
    with pytest.raises(ValueError, match="single build"):
        compare_runs([before, after], [after])
    pair = after["results"]["glu_jvp"]
    pair["vtc"]["event_indices"] = [0]
    with pytest.raises(ValueError, match="event attribution"):
        compare_runs([before], [after])
    pair["vtc_over_ref"]["forward_jvp_kernels"] = 1
    with pytest.raises(ValueError, match="inconsistent"):
        compare_runs([before], [after])
    del pair["vtc_over_ref"]
    with pytest.raises(ValueError, match="missing paired"):
        compare_runs([before], [after])
