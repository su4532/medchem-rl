"""Recompute descriptive paired results from counts without private traces or an SDK."""

from collections import defaultdict
import csv
from itertools import product
from statistics import mean
from panel import HERE, protocol, require
from export_scores import FIELDS

CONDITIONS = (
    "base",
    "update-100",
    "update-200",
    "update-300",
    "update-400",
    "update-450",
    "update-500",
    "full-base-0.58",
    "full-300-0.05",
)


def paired(left, right):
    require(left.keys() == right.keys() and len(left) == 8, "Mismatched targets")
    deltas = [right[t] - left[t] for t in left]
    observed = abs(sum(deltas))
    hits = sum(
        abs(sum(s * d for s, d in zip(signs, deltas))) >= observed - 1e-9
        for signs in product((-1, 1), repeat=len(deltas))
    )
    return mean(deltas), hits / 2 ** len(deltas)


def compute(path=HERE / "evidence/heldout.csv"):
    data = protocol()
    cells = defaultdict(dict)
    expected = set()
    for label in data["heldout"]:
        start = (
            data["seed_domains"]["evaluation"] + list(data["cases"]).index(label) * 32
        )
        expected.update((label, seed) for seed in range(start, start + 8))
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        require(tuple(reader.fieldnames) == FIELDS, "Unexpected columns")
        for row in reader:
            name, target = row["condition"], row["target"]
            values = {k: int(row[k]) for k in FIELDS[2:]}
            key = target, values["seed"]
            require(
                key in expected and key not in cells[name],
                "Missing pairing or duplicate",
            )
            spec = data["cases"][target]
            require(
                values["budget"] == spec["total_budget"]
                and values["elites"] == spec["elite_count"]
                and 0 <= values["recovered"] <= min(values["elites"], values["assays"])
                and values["assays"] < values["budget"]
                and values["cutoff"] in (0, 1)
                and values["generated"] >= values["turns"] >= values["assays"],
                "Bad counts",
            )
            cells[name][key] = values
    require(set(cells) == set(CONDITIONS), "Unexpected conditions")
    scores = {}
    for name in CONDITIONS:
        group = cells[name]
        require(group.keys() == expected, "Incomplete pairing")
        per_target = {
            label: mean(
                100 * v["recovered"] / v["elites"]
                for (t, _), v in group.items()
                if t == label
            )
            for label in data["heldout"]
        }
        scores[name] = dict(
            targets=per_target,
            recall=mean(per_target.values()),
            cutoffs=sum(v["cutoff"] for v in group.values()),
            assays=sum(v["assays"] for v in group.values()),
            generated=mean(v["generated"] for v in group.values()),
        )
    return scores


if __name__ == "__main__":
    scores = compute()
    print(
        "20% assay budget, eight targets x eight seeds. New assays summed, tokens per rollout."
    )
    print(
        "Policy           Recall   Cutoffs   Assays   Tokens    Comparator       Delta pp    p"
    )
    for key, row in scores.items():
        ref = "full-base-0.58" if key.startswith("full-") else "base"
        delta, p = paired(scores[ref]["targets"], row["targets"])
        compare = "" if key == ref else f"{ref:16} {delta:+7.2f}    {p:.4f}"
        print(
            f"{key:16} {row['recall']:5.2f}%   {row['cutoffs']:2}/64   "
            f"{row['assays']:5}   {row['generated']:7,.0f}    {compare}"
        )
    delta, p = paired(scores["update-450"]["targets"], scores["update-500"]["targets"])
    print(f"500 minus 450  {delta:+.2f} pp, two-sided target sign-flip p = {p:.4f}")
