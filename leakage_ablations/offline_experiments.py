"""Run archived-data reference baselines and matched Figure 7 controls."""

import argparse
from collections import defaultdict, deque
from functools import lru_cache
import gzip
import json
from pathlib import Path
import random
import re
from statistics import mean, median

from leakage_ablations.assay_recall import prepare, score, sha256
from leakage_ablations.worlds import elite_ids, shuffled_assay_world


def panel_data(panel, *, require_split=True):
    manifest = json.loads((panel / "manifest.json").read_bytes())
    split_path = panel / "splits.json"
    split = json.loads(split_path.read_bytes()) if require_split or split_path.exists() else None
    views = {}
    for row in manifest["environments"]:
        view_id = row["environment_id"]
        path = (panel / row["file"]).resolve()
        if not path.is_relative_to(panel.resolve()):
            raise ValueError("Environment path escapes panel")
        blob = path.read_bytes()
        if sha256(blob) != row["sha256"] or view_id in views:
            raise ValueError(f"Unverified environment: {view_id}")
        view = json.loads(gzip.decompress(blob))
        if view["environment_id"] != view_id:
            raise ValueError(f"Environment ID mismatch: {view_id}")
        views[view_id] = (row, view)
    if split is None:
        return views, None
    assignments = split["train"] + split["validation"] + split["test"]
    if len(assignments) != len(views) or set(assignments) != views.keys():
        raise ValueError("Split does not cover the panel exactly once")
    roles = {view: role for role in ("train", "validation", "test") for view in split[role]}
    if any(len({roles[view] for view in group}) != 1 for group in split["indivisible_groups"]):
        raise ValueError("Linked group crosses splits")
    return views, split


def figure4(panel, views, split, seed):
    sample = prepare(panel, seed)
    training = defaultdict(list)
    pooled = []
    for view_id in split["train"]:
        row, data = views[view_id]
        endpoint = endpoint_name(row)
        for node in data["nodes"]:
            record = node["measurement"]
            if record["relation"] == "=":
                if endpoint is not None:
                    training[endpoint].append(record["p_activity"])
                pooled.append(record["p_activity"])
    priors = {endpoint: median(values) for endpoint, values in training.items()}
    global_median = median(pooled)
    test = set(split["test"])
    sample["records"] = {
        key: row for key, row in sample["records"].items() if row["view_id"] in test
    }
    fallback = [key for key, val in sample["records"].items()
                if endpoint_name(views[val["view_id"]][0]) not in priors]
    predictions = {
        key: priors.get(endpoint_name(views[val["view_id"]][0]), global_median)
        for key, val in sample["records"].items()
    }
    return {
        "panel_sha256": sample["panel_sha256"], "sample_seed": seed,
        "fit_split": "train", "evaluation_split": "test",
        "fit_views": len(split["train"]), "evaluation_views": len(test),
        "endpoint_priors": priors, "global_prior": global_median,
        "training_exact_count": len(pooled), "pooled_fallback_samples": len(fallback),
        "results": {
            "endpoint_median": score(sample, predictions),
            "pooled_median": score(sample, dict.fromkeys(sample["records"], global_median)),
        },
    }


def endpoint_name(row):
    goal = row["public_context"]["program_goal"]
    match = re.match(r"Improve measured (\S+) potency for ", goal)
    return match[1] if match else None


def exact_shells(data):
    neighbors = {node["id"]: set() for node in data["nodes"]}
    for edge in data["edges"]:
        left, right = edge["source"], edge["target"]
        neighbors[left].add(right)
        neighbors[right].add(left)

    @lru_cache(None)
    def shells(source):
        queue = deque([(source, 0)])
        seen = {source}
        buckets = [[], [], []]
        while queue:
            current, distance = queue.popleft()
            if distance == 3:
                continue
            for neighbor in neighbors[current]:
                if neighbor not in seen:
                    seen.add(neighbor)
                    buckets[distance].append(neighbor)
                    queue.append((neighbor, distance + 1))
        return tuple(tuple(sorted(bucket)) for bucket in buckets)

    return shells


def reveal(data):
    return {node["id"]: node["measurement"] for node in data["nodes"]}


def acquire(shells, records, start, budget, seed, policy):
    rng = random.Random(seed)
    measured = [start]
    seen = {start}
    while len(measured) < budget:
        options = [(branch, hop, bucket) for branch in measured
                   for hop, bucket in enumerate(shells(branch), start=1)
                   if any(node not in seen for node in bucket)]
        if not options:
            break
        if policy == "highest_observed_branch":
            def activity(option):
                record = records[option[0]]
                return record["p_activity"] if record["relation"] == "=" else float("-inf")

            best = max(map(activity, options))
            options = [option for option in options if activity(option) == best]
        _, _, bucket = rng.choice(options)
        endpoint = rng.choice([node for node in bucket if node not in seen])
        measured.append(endpoint)
        seen.add(endpoint)
    return measured


def figure7(views, seed, repeats, *, budget_percent=5):
    if budget_percent not in (5, 10):
        raise ValueError("Figure 7 supports the frozen 5% and paper 10% budgets")
    rows = []
    for view_id, (row, original) in sorted(views.items()):
        start = row["start_id"]
        budget = row["total_budget"]
        if budget != (len(original["nodes"]) * budget_percent) // 100:
            raise ValueError(f"Unexpected frozen assay budget: {view_id}")
        shells = exact_shells(original)
        original_records = reveal(original)
        original_elites = elite_ids(original)
        for repeat in range(repeats):
            perm_seed = int(sha256(f"{seed}:{view_id}:{repeat}:perm".encode())[:16], 16)
            policy_seed = int(sha256(f"{seed}:{view_id}:{repeat}:policy".encode())[:16], 16)
            shuffled, _ = shuffled_assay_world(original, start, perm_seed)
            shuffled_elites = elite_ids(shuffled)
            shuffled_records = reveal(shuffled)
            for policy in ("legal_random", "highest_observed_branch"):
                real_ids = acquire(shells, original_records, start, budget, policy_seed, policy)
                shuffled_ids = acquire(shells, shuffled_records, start, budget, policy_seed, policy)
                if policy == "legal_random" and real_ids != shuffled_ids:
                    raise AssertionError("Feedback changed the random policy trajectory")
                for condition, measured, elites in (
                    ("real_feedback", real_ids, original_elites),
                    ("shuffled_world", shuffled_ids, shuffled_elites),
                    ("misleading_feedback", shuffled_ids, original_elites),
                ):
                    hits = len(set(measured) & elites)
                    rows.append({
                        "view_id": view_id, "provenance_group": row["provenance_group"],
                        "policy": policy, "condition": condition, "repeat": repeat,
                        "permutation_seed": perm_seed, "policy_seed": policy_seed,
                        "assay_budget_including_start": budget, "assays_used": len(measured),
                        "trajectory_sha256": sha256(json.dumps(measured).encode()),
                        "elite_count": len(elites), "elites_recovered": hits,
                        "elite_recall_percent": 100 * hits / len(elites),
                    })
    by_view = defaultdict(list)
    for row in rows:
        key = (row["policy"], row["condition"], row["view_id"])
        by_view[key].append(row["elite_recall_percent"])
    by_condition = defaultdict(list)
    for (policy, condition, _), values in by_view.items():
        by_condition[policy, condition].append(mean(values))
    summary = [{"policy": policy, "condition": condition, "views": len(values),
                "mean_elite_recall_percent": mean(values)}
               for (policy, condition), values in sorted(by_condition.items())]
    return {"seed": seed, "repeats_per_view": repeats, "view_count": len(views),
            "budget_percent": budget_percent,
            "budget_rule": f"floor({budget_percent / 100:g}*N) including start",
            "summary": summary, "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--figure", choices=("4", "7", "both"), default="both")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    views, split = panel_data(args.panel, require_split=args.figure != "7")
    manifest = json.loads((args.panel / "manifest.json").read_bytes())
    budget_percent = manifest.get("budget_percent", 5)
    args.output.mkdir(parents=True, exist_ok=True)
    for number, experiment in (
        ("4", lambda: figure4(args.panel, views, split, args.seed)),
        ("7", lambda: figure7(views, args.seed, args.repeats, budget_percent=budget_percent)),
    ):
        if args.figure not in ("both", number):
            continue
        path = args.output / f"figure{number}.json"
        result = experiment()
        with path.open("x", encoding="utf-8") as output:
            output.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(path, flush=True)


if __name__ == "__main__":
    main()
