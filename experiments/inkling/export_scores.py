"""Rebuild the public numeric table from the three private experiment reports."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from panel import protocol, require

FIELDS = (
    "condition",
    "target",
    "seed",
    "budget",
    "elites",
    "recovered",
    "assays",
    "turns",
    "generated",
    "cutoff",
)


def records(workspace):
    def report(relative, expected=None):
        content = (workspace / relative).read_bytes()
        if expected:
            require(sha256(content).hexdigest() == expected, "Unexpected report digest")
        return json.loads(content)

    sync = report(
        "rl_length_from400_20261226/results/report.json",
        "2b5f58e3de66c79c137f3ebd1e70b69d57955667ed5da2049d2d5a1d032c298d",
    )
    root = Path("rl_async32_450_20261227/heldout")
    last = report(
        root / "report.json", report(root / "verified.json")["hashes"]["report.json"]
    )
    effort = report("rl_effort_full_20261225/results/report.json")
    fixed = {**sync["evaluations"], "update-500": last["evaluation"]}
    plan = protocol()
    for name, result in fixed.items():
        for target in plan["heldout"]:
            for e in result["targets"][target]["episodes"]:
                yield (
                    name,
                    target,
                    e["seed"],
                    e["total_budget"],
                    e["elite_count"],
                    e["elite_recovered"],
                    e["new_assays"],
                    e["turns"],
                    e["output_tokens"],
                    int(e["termination"] == "output_limit"),
                )
    for label, key in (
        ("full-base-0.58", "base_adjusted"),
        ("full-300-0.05", "ppo_reference"),
    ):
        for target in plan["heldout"]:
            for e in effort["panels"][key]["targets"][target]["episodes"]:
                yield (label, target, *(e[k] for k in FIELDS[2:]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = list(records(args.workspace))
    require(len(rows) == 9 * 64, "Incomplete reports")
    with args.output.open("x", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(FIELDS)
        writer.writerows(rows)
