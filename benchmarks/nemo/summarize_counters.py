"""Match raw Nsight Compute counters to the independently timed NeMo launches."""

import argparse
import ast
import csv
import json
import math
import sys
from pathlib import Path

from summarize import control, read, timing

METRICS = {
    "warp_instructions": ("sm__inst_executed.sum", "inst"),
    "tensor_instructions": ("sm__inst_executed_pipe_tensor.sum", "inst"),
    "occupancy_percent": ("sm__warps_active.avg.pct_of_peak_sustained_active", "%"),
    "issue_active_percent": ("sm__issue_active.avg.pct_of_peak_sustained_active", "%"),
}
for action in ("local_op_ld", "local_op_st", "global_op_ld", "global_op_st", "global_op_red", "global_op_atom"):
    METRICS[action.replace("_op_", "_") + "_sectors"] = (f"l1tex__t_sectors_pipe_lsu_mem_{action}.sum", "sector")


def counters(path):
    # Ignore the profiler's connection messages and warnings before the header.
    with path.open(newline="") as source:
        records = csv.DictReader(line for line in source if not line.startswith("=="))
        units = next(records, {})
        for metric, unit in METRICS.values():
            if units.get(metric) != unit:
                raise ValueError(f"{path} needs {metric} in {unit}")
        for index, row in enumerate(records):
            if int(row["ID"]) != index:
                raise ValueError(f"Missing or reordered launch in {path} at index {index}")
            # The function filter also catches PyTorch's scatter kernel.
            # The raw CSV has its demangled name. Reject any other extra work.
            if not row["Kernel Name"].startswith("void at::_scatter_gather_elementwise_kernel<"):
                yield row


def launch_counts(row, launch, capability):
    grid = tuple(launch["grid"])
    if (
        row is None
        or row["Kernel Name"] != launch["name"]
        or ast.literal_eval(row["Grid Size"]) != grid + (1,) * (3 - len(grid))
        or math.prod(ast.literal_eval(row["Block Size"])) != 32 * launch["warps"]
        or row["CC"] != ".".join(map(str, capability))
    ):
        raise ValueError(f"Profiler dispatch differs from {launch['name']} {grid}")
    values = {}
    for key, (metric, unit) in METRICS.items():
        value = (float if unit == "%" else int)(row[metric].replace(",", ""))
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid counter {metric} for {launch['name']}")
        values[key] = value
    if not values["warp_instructions"]:
        raise ValueError(f"No instructions recorded for {launch['name']}")
    return {
        "programs": math.prod(grid),
        "warps": launch["warps"],
        "static_spills": launch["spills"],
        **values,
        "local_sectors": values["local_ld_sectors"] + values["local_st_sectors"],
        "atomic_sectors": values["global_red_sectors"] + values["global_atom_sectors"],
        "cubin_sha256": launch["cubin_sha256"],
    }


def match(case, pair, revision):
    side = case["checkout"]
    arm = pair[side]
    signature = case["signature"]
    if (
        case["dirty"]
        or pair["benchmark_commit"] != revision
        or any(case[k] != arm[k] for k in ("commit", "signature", "launches", "tuning"))
    ):
        raise ValueError(f"Profile does not match timed {side} build, inputs or launches")
    timing(pair, "backward", "phase")
    if not case["errors"] or case["errors"].keys() != arm["errors"].keys():
        raise ValueError("Incomplete profile checks")
    for name, error in case["errors"].items():
        l2, linf = signature["limits"]
        if not (0 <= error["l2"] <= l2 and 0 <= error["linf"] <= linf):
            raise ValueError(f"Profile failed FP64 check for {name}")
    launches = case["launches"]["backward"]
    if not launches or case["profiled"] != [launch["name"] for launch in launches]:
        raise ValueError("Profile differs from recorded backward sequence")
    return launches


def summarize(series):
    controls = None
    for name, prefix, directory in series:
        profile = json.loads(Path(prefix + ".json").read_text())
        timed = read(directory)
        rows = counters(Path(prefix + ".csv"))
        current = {}
        cases = profile["cases"]
        if not cases or len({case["checkout"] for case in cases}) != 1:
            raise ValueError(f"Expected one profiled arm in {prefix}")
        for case in cases:
            sig = case["signature"]
            key = sig["op"], sig["config"]
            if key in current or key not in timed:
                raise ValueError(f"Repeated or untimed case {key} in {prefix}")
            current[key] = control(timed[key])
            launches = match(case, timed[key], profile["benchmark_commit"])
            for i, launch in enumerate(launches):
                counts = launch_counts(next(rows, None), launch, sig["capability"])
                yield dict(series=name, case="/".join(key), index=i, kernel=launch["name"], **counts)
        if next(rows, None) is not None:
            raise ValueError(f"Unexpected launches in {prefix}")
        if controls is not None and current != controls:
            raise ValueError(f"Cases or controls differ for {name}")
        controls = current


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--series", nargs=3, action="append", required=True, metavar=("NAME", "PROFILE", "TIMINGS"))
    args = parser.parse_args()
    if len({name for name, _, _ in args.series}) != len(args.series):
        parser.error("Each series needs a different name")
    rows = list(summarize(args.series))
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
