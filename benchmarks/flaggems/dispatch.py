"""Cross-check the observed CUDA specializations against the source ledger."""

import csv
from pathlib import Path
import re


def manifest():
    with Path(__file__).with_name("integrations.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    lookup = {entry["op"]: entry for entry in rows}
    if len(lookup) != len(rows):
        raise ValueError("Duplicate operator in integrations.csv")
    return lookup


def definition(launch):
    # A generated pointwise kernel appends its materialized rank.
    return re.sub(r"_kernel_rank_\d+$", "", launch["kernel"])


def verify_dispatch(entry, row):
    """A numerically correct special case can still launch a different kernel."""
    if row["phase"] != entry["phase"] or row["op"] != entry["op"]:
        raise ValueError("Wrong derivative for the selected operator")
    primal = entry["primal"].rsplit(":", 1)[-1]
    handwritten = {s.rsplit(":", 1)[-1] for s in entry["handwritten"].split("|")}
    generated = row["arm"] == "vtc"
    if row["phase"] == "forward_jvp":
        launches = [definition(k) for k in row["joint"]]
        if generated:
            forward, derivatives, prefix = [], launches, "fwddiffe"
        else:
            forward, derivatives, prefix = launches[:1], launches[1:], ""
    else:
        forward = [definition(k) for k in row["forward"]]
        derivatives = [definition(k) for k in row["derivative"]]
        prefix = "revdiffe"
    if forward and primal not in forward:
        raise RuntimeError(f"Expected primal {primal}, observed {forward}")
    expected = {prefix + primal} if generated else handwritten
    if not derivatives or set(derivatives) - expected:
        raise RuntimeError(
            f"Expected derivative of {primal} in {expected}, observed {derivatives}"
        )
