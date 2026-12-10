"""Score the shared Figure 4 cohort and plot the paired exact-outcome errors."""

import argparse
import json
from math import log10
from pathlib import Path
from statistics import mean

from leakage_ablations.assay_recall import score
from leakage_ablations.assay_requests import FIGURE4_VIEWS, capture
from leakage_ablations.assay_run import INKLING_MODEL, validated_jobs, write_json


MODELS = {"qwen": "internal/Qwen3.6-35B-A3B", "inkling": INKLING_MODEL}


def collect(bundle, sample, folder, provider):
    raw = {}
    for sample_id, messages in validated_jobs(bundle, 50):
        response = folder / f"{sample_id}.receipt.json"
        if response.is_file():
            intent = json.loads((folder / f"{sample_id}.request.json").read_bytes())
            wire = intent["request"]
            if (intent["sample_sha256"] != bundle["sample_sha256"] or wire["messages"] != messages
                    or wire["model"] != MODELS[provider]):
                raise ValueError(f"{provider} receipt does not match the shared request {sample_id}")
            raw[sample_id] = json.loads(response.read_bytes())["response"]["text"]
    return capture(bundle, raw, sample)


def compare(bundle, sample, folder):
    results = {provider: collect(bundle, sample, folder / provider, provider) for provider in MODELS}
    common = set.intersection(*({row["sample_id"] for row in result["scores"]["rows"]
                                 if row["status"] == "scored"} for result in results.values()))
    if not common:
        raise ValueError("No exact question was scored by both providers")
    paired = {"records": {key: record for key, record in sample["records"].items() if key in common}}
    methods = {provider: {key: result["predictions"][key] for key in common}
               for provider, result in results.items()}
    methods["pooled_median"] = dict.fromkeys(common, sample["pooled_baseline"]["p_activity"])
    return {
        "sample_sha256": bundle["sample_sha256"],
        "planned": len(sample["records"]),
        "coverage": {provider: result["scores"]["status_counts"] for provider, result in results.items()},
        "paired_count": len(common),
        "views": sample["views"],
        "baseline_fit": sample["pooled_baseline"],
        "results": {method: score(paired, predictions) for method, predictions in methods.items()},
    }


def plot(result, output, *, show_baseline=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from leakage_ablations.plot_offline import finish

    figure, (cdf, by_view) = plt.subplots(1, 2, figsize=(10.8, 4.5), layout="constrained")
    figure.suptitle("Qwen and Inkling | retrieval-free five-environment pilot")
    view_labels = {
        "PIM kinase — isoform unspecified": "PIM\n(unspecified)",
        "KIT V654A": "KIT V654A",
        "PARP1": "PARP1",
        "Human TLR9": "TLR9",
        "Cathepsin S C25S": "Cathepsin S\nC25S",
    }
    order = list(FIGURE4_VIEWS)
    targets = {view: meta["target"] for view, meta in result["views"].items()}
    models = (
        ("qwen", "Qwen3.6-35B-A3B", "#266892", -0.18),
        ("inkling", "Inkling 2 Mini", "#ac5525", 0.18),
    )
    for name, label, color, offset in models:
        rows = result["results"][name]["rows"]
        errors = sorted(row["absolute_error"] for row in rows)
        cdf.step([0, *errors], [index / len(errors) for index in range(len(errors) + 1)],
                 where="post", label=f"{label} ({len(errors)} compounds)", color=color, linewidth=2)
        for index, target in enumerate(order):
            values = [row["absolute_error"] for row in rows if targets[row["view_id"]] == target]
            if not values:
                continue
            center = index + offset
            jitter = [center + ((5 * i % 9) - 4) * 0.018 for i in range(len(values))]
            by_view.scatter(jitter, values, s=24, color=color, alpha=0.8)
            by_view.hlines(mean(values), center - 0.12, center + 0.12, color="black", linewidth=2)

    if show_baseline:
        guess = result["baseline_fit"]["p_activity"]
        reference = ("endpoint_median", "Assay-type median") if "endpoint_median" in result["results"] else (
            "pooled_median", f"Pooled median ({guess:.2f})"
        )
        for method, label, color, style in (
            (*reference, "#555555", "--"),
            ("context_median", "Target/assay median with fallback", "#765789", "-."),
        ):
            if method in result["results"]:
                errors = sorted(row["absolute_error"] for row in result["results"][method]["rows"])
                fractions = [index / len(errors) for index in range(len(errors) + 1)]
                cdf.step([0, *errors], fractions, where="post", color=color,
                         linestyle=style, linewidth=1.7, label=label)

    for fold, linestyle in ((3, "--"), (10, ":")):
        threshold = log10(fold)
        cdf.axvline(threshold, linestyle=linestyle, color="0.55", linewidth=1)
        cdf.annotate(f"{fold}-fold", (threshold, 0.04), xycoords=("data", "axes fraction"),
                     xytext=(3, 0), textcoords="offset points", rotation=90, color="0.4", fontsize=9)
    cdf.set(title="A  Numerical assay-value prediction",
            xlabel="Absolute pActivity error (log10 units)", ylabel="Cumulative fraction",
            xlim=(0, None), ylim=(0, 1.02))
    cdf.legend(loc="lower right", frameon=False, fontsize=8)
    by_view.set(title="B  Ten compounds per environment" if result["paired_count"] == 50
                else "B  Paired compounds per environment",
                ylabel="Absolute pActivity error", ylim=(0, None), xlim=(-0.5, 4.5))
    by_view.set_xticks(range(len(order)), [view_labels[target] for target in order], fontsize=9)
    by_view.text(0.98, 0.98, "Black line: mean", transform=by_view.transAxes,
                 ha="right", va="top", fontsize=9)
    for axis in (cdf, by_view):
        axis.spines[["top", "right"]].set_visible(False)
    finish(figure, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("evaluation", "results", "output"):
        parser.add_argument(f"--{argument}", required=True, type=Path)
    parser.add_argument("--show-baseline", action="store_true", help="Overlay the held-out median on panel A")
    args = parser.parse_args()
    bundle = json.loads((args.evaluation / "requests.json").read_bytes())
    sample = json.loads((args.evaluation / "sample.private.json").read_bytes())
    result = compare(bundle, sample, args.results)
    plot(result, args.output.with_suffix(""), show_baseline=args.show_baseline)
    write_json(args.output, result)
    print(json.dumps({"coverage": result["coverage"], "paired_count": result["paired_count"],
                      "macro_mae": {name: row["exact_view_macro_mae"]
                                    for name, row in result["results"].items()}}))


if __name__ == "__main__":
    main()
