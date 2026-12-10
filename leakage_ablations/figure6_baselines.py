"""Run observation-only Figure 6 controls on the archived 139-view roster."""

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import random
from statistics import mean

from leakage_ablations.assay_recall import sha256
from leakage_ablations.assay_run import write_json
from leakage_ablations.worlds import exact_pactivities, score_elite_recall


ARMS = ("legal_random", "graph_gp_ei")


def adjacency(data):
    neighbors = {row["id"]: set() for row in data["nodes"]}
    for edge in data["edges"]:
        a, b = edge["source"], edge["target"]
        neighbors[a].add(b)
        neighbors[b].add(a)
    return neighbors


def exposed_neighborhoods(neighbors, measured):
    """Only reveal an edge if at least one endpoint has been assayed."""
    visible = {node: {node} for node in measured}
    for node in measured:
        for neighbor in neighbors[node]:
            visible[node].add(neighbor)
            visible.setdefault(neighbor, {neighbor}).add(node)
    return visible


def graph_gp_ei(visible, measured_exact, candidates, rng):
    import numpy as np
    from scipy.special import logsumexp

    from harness.frontier_bo_policy import SETTINGS, component_posterior, log_expected_improvement, tanimoto

    # Binary closed-neighborhood fingerprints use the edges visible this turn.
    columns = {node: i for i, node in enumerate(visible)}
    nodes = [*measured_exact, *candidates]
    features = np.zeros((len(nodes), len(columns)), dtype=float)
    for i, node in enumerate(nodes):
        features[i, [columns[neighbor] for neighbor in visible[node]]] = 1
    count = len(measured_exact)
    train, test = features[:count], features[count:]
    train_kernel, cross = tanimoto(train, train), tanimoto(test, train)
    y = np.asarray(list(measured_exact.values()))
    incumbent = float(y.max() - y[0])
    evidence, improvement = [], []
    for signal in SETTINGS["signal_sd_grid"]:
        for noise in SETTINGS["noise_sd_grid"]:
            ll, prediction, variance = component_posterior(train_kernel, cross, y - y[0], signal, noise)
            evidence.append(ll)
            improvement.append(log_expected_improvement(prediction, np.sqrt(variance), incumbent))
    utility = logsumexp(np.asarray(evidence)[:, None] + improvement, axis=0)
    best = utility.max()
    return rng.choice([node for node, value in zip(candidates, utility) if best - value <= 1e-12])


def rollout(neighbors, labels, start, budget, seed, arm):
    measured = {start}
    exact = {start: labels[start]}
    rng = random.Random(seed)
    trajectory = [start]
    while len(trajectory) < budget:
        visible = exposed_neighborhoods(neighbors, trajectory)
        candidates = sorted(visible.keys() - measured)
        if not candidates:
            break
        selected = rng.choice(candidates) if arm == "legal_random" else graph_gp_ei(
            visible, exact, candidates, rng)
        trajectory.append(selected)
        measured.add(selected)
        if selected in labels:
            exact[selected] = labels[selected]
    return trajectory


def evaluate(panel, repeats, seed):
    raw = (panel / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    roster = manifest["environments"]
    if (len(roster), len({row["environment_id"] for row in roster}),
            manifest["budget_percent"], len({row["provenance_group"] for row in roster})) != (139, 139, 10, 112):
        raise ValueError("Expected the frozen 139-view, 10% archive roster")
    rows = []
    for index, row in enumerate(roster, start=1):
        blob = (panel / row["file"]).read_bytes()
        if sha256(blob) != row["sha256"]:
            raise ValueError(f"Archive digest changed for {row['environment_id']}")
        data = json.loads(gzip.decompress(blob))
        view, start, budget = row["environment_id"], row["start_id"], row["total_budget"]
        if (data["environment_id"] != view or len(data["nodes"]) != row["compound_count"]
                or budget != len(data["nodes"]) // 10):
            raise ValueError(f"Archive metadata changed for {view}")
        labels, graph = exact_pactivities(data), adjacency(data)
        for repeat in range(repeats):
            repeat_seed = int(sha256(f"{seed}:{view}:{repeat}".encode())[:16], 16)
            for arm in ARMS:
                trajectory = rollout(graph, labels, start, budget, repeat_seed, arm)
                rows.append({
                    "arm": arm, "view_id": view, "provenance_group": row["provenance_group"],
                    "repeat": repeat, "seed": repeat_seed, "assay_budget_including_start": budget,
                    "terminal_reason": "budget_exhausted" if len(trajectory) == budget else "frontier_exhausted",
                    "trajectory_sha256": sha256(json.dumps(trajectory).encode()),
                    **score_elite_recall(data, trajectory, start),
                })
        if index % 20 == 0 or index == len(roster):
            print(f"Scored {index}/{len(roster)} views", flush=True)

    per_arm = {}
    for arm in ARMS:
        views = defaultdict(list)
        for row in rows:
            if row["arm"] == arm:
                views[row["view_id"]].append(row)
        per_arm[arm] = {
            key: mean(mean(row[key] for row in runs) for runs in views.values())
            for key in ("starting_elite_recall_percent", "final_elite_recall_percent",
                        "elite_recall_change_pp", "measured_distinct")
        }
    return {
        "schema": "figure6-offline-graph-controls-v1", "panel_sha256": sha256(raw),
        "views": len(roster), "provenance_groups": manifest["provenance_groups"], "budget_percent": 10,
        "repeats_per_view": repeats, "seed": seed,
        "protocol": "All unmeasured one-edge neighbors of any assayed compound. Uniform random or GP mixture EI "
                    "with Tanimoto on exposed graph neighborhoods. Exact feedback only in the GP likelihood. "
                    "Per-view mean over repeats, then equal-weight mean over views.",
        "summary": per_arm, "rows": rows,
    }


def plot(result, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from leakage_ablations.plot_offline import finish

    figure, ax = plt.subplots(figsize=(7.0, 2.9), layout="constrained")
    labels = ["Legal random", "Bayesian optimization (graph GP)"]
    values = [result["summary"][arm]["final_elite_recall_percent"] for arm in ARMS]
    bars = ax.barh(labels, values, color=["#576576", "#266892"], height=0.45)
    ax.bar_label(bars, labels=[f"{value:.1f}%" for value in values], padding=5)
    ax.set(xlabel="Mean elite recall at 10% assay allowance (%)",
           title=f"Figure 6 · Offline controls ({result['views']} views)", xlim=(0, max(values) * 1.22 + 1))
    ax.invert_yaxis()
    finish(figure, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261205)
    args = parser.parse_args()
    if args.repeats < 1 or args.output.exists():
        parser.error("Expected a positive repeat count and a fresh output path")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = evaluate(args.panel, args.repeats, args.seed)
    write_json(args.output, result)
    plot(result, args.output.with_suffix(""))
    print(json.dumps(result["summary"]))


if __name__ == "__main__":
    main()
