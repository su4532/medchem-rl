"""Render publication-format reference and control plots from saved JSON."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
from statistics import mean


def figure4(plt, result, output):
    figure, ax = plt.subplots(figsize=(6.2, 4.1), layout="constrained")
    for key, label, color in (
        ("pooled_median", "Pooled training median", "#576576"),
        ("endpoint_median", "Endpoint-specific training median", "#00696f"),
    ):
        scored = result["results"][key]
        errors = sorted(row["absolute_error"] for row in scored["rows"] if "absolute_error" in row)
        counts = [index / len(errors) for index in range(len(errors) + 1)]
        ax.step([0, *errors], counts, where="post", label=label, color=color, linewidth=2.2)
    ax.set(xlabel="Absolute error (pActivity units)", ylabel="Cumulative fraction of exact labels",
           xlim=(0, None), ylim=(0, 1.02), title="Figure 4 reference baselines")
    ax.text(.98, .27, f"{result['evaluation_views']} held-out views",
            transform=ax.transAxes, ha="right", color="#394552", fontsize=9)
    ax.legend(loc="lower right", frameon=False)
    finish(figure, output / "figure4-reference")


def grouped_interval(rows, seed=20261204):
    grouped = defaultdict(lambda: defaultdict(list))
    for row in rows:
        grouped[row["provenance_group"]][row["view_id"]].append(row["elite_recall_percent"])
    clusters = [[mean(repeats) for repeats in views.values()] for views in grouped.values()]
    rng = random.Random(seed)
    estimates = []
    for _ in range(2000):
        sampled = rng.choices(clusters, k=len(clusters))
        estimates.append(mean(value for group in sampled for value in group))
    estimates.sort()
    return estimates[49], estimates[1949]


def figure7(plt, result, output):
    grouped = defaultdict(list)
    for row in result["rows"]:
        grouped[row["policy"], row["condition"]].append(row)
    summary = {(row["policy"], row["condition"]): row["mean_elite_recall_percent"]
               for row in result["summary"]}
    effects = {}
    for policy in ("legal_random", "highest_observed_branch"):
        reference = {(row["view_id"], row["repeat"]): row for row in grouped[policy, "real_feedback"]}
        for condition in ("shuffled_world", "misleading_feedback"):
            paired = []
            for row in grouped[policy, condition]:
                baseline = reference[row["view_id"], row["repeat"]]
                paired.append({**row, "elite_recall_percent":
                               row["elite_recall_percent"] - baseline["elite_recall_percent"]})
            effects[f"{policy}:{condition}"] = {
                "mean_change_percentage_points": summary[policy, condition] - summary[policy, "real_feedback"],
                "provenance_cluster_bootstrap_95_percent_interval_pp": grouped_interval(paired),
            }
    (output / "figure7-paired-effects.json").write_text(
        json.dumps(effects, indent=2) + "\n", encoding="utf-8")
    figure, axes = plt.subplots(1, 2, figsize=(8.4, 4.1), sharey=True, layout="constrained")
    for ax, alternative, title in (
        (axes[0], "shuffled_world", "A  Shuffled world"),
        (axes[1], "misleading_feedback", "B  Misleading feedback"),
    ):
        for index, (condition, label, color) in enumerate((
            ("real_feedback", "Real feedback", "#576576"),
            (alternative, "Shuffled feedback", "#cf7251"),
        )):
            policies = ("legal_random", "highest_observed_branch")
            levels = [summary[policy, condition] for policy in policies]
            intervals = [grouped_interval(grouped[policy, condition]) for policy in policies]
            errors = [[max(0, mid-lo) for mid, (lo, hi) in zip(levels, intervals)],
                      [max(0, hi-mid) for mid, (lo, hi) in zip(levels, intervals)]]
            ax.bar([position + (index-.5)*.33 for position in (0, 1)], levels, width=.31,
                   label=label, color=color, yerr=errors, capsize=3)
        ax.set_xticks([0, 1], ["Legal random", "Highest observed\nbranch"])
        ax.set_title(title, loc="left", weight="bold")
        ax.set_ylim(bottom=0)
        ax.legend(frameon=False, loc="upper left", fontsize=8)
    axes[0].set_ylabel("Mean elite recall (%)")
    axes[0].set_ylim(0, axes[0].get_ylim()[1] * 1.16)
    figure.suptitle(f"Figure 7 offline controls   |   {result['view_count']} views, "
                    f"{result['repeats_per_view']} repeats, {result.get('budget_percent', 5)}% assay allowance")
    finish(figure, output / "figure7-offline")


def finish(figure, stem):
    for ax in figure.axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.19)
        ax.set_axisbelow(True)
    figure.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    figure.savefig(stem.with_suffix(".png"), dpi=280, bbox_inches="tight")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--figure", choices=("4", "7", "both"), default="both")
    args = parser.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for name, plot in (("figure4", figure4), ("figure7", figure7)):
        if args.figure not in ("both", name[-1]):
            continue
        result = json.loads((args.results / f"{name}.json").read_text(encoding="utf-8"))
        plot(plt, result, args.results)


if __name__ == "__main__":
    main()
