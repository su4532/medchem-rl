"""Compare live Figure 4 predictions with matched training-only medians."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median

from leakage_ablations.assay_recall import prepare, score
from leakage_ablations.assay_requests import capture, prepare_requests
from leakage_ablations.offline_experiments import endpoint_name, panel_data, reveal


def compare(panel, capture_record, seed=20261204):
    views, split = panel_data(panel)
    sample = prepare(panel, seed)
    bundle = prepare_requests(panel, sample)
    replay = capture(bundle, capture_record["raw_responses"], sample)
    for field in ("predictions", "scores"):
        if replay[field] != capture_record[field]:
            raise ValueError(f"Transferred capture does not reproduce: {field}")

    evaluation_views = {
        sample["records"][key]["view_id"] for key in bundle["requests"]
    }
    linked = {
        view for group in split["indivisible_groups"] if evaluation_views.intersection(group)
        for view in group
    }
    training = [view for view in split["train"] if view not in linked | evaluation_views]
    values_by_endpoint = defaultdict(list)
    pooled = []
    for view in training:
        row, data = views[view]
        endpoint = endpoint_name(row)
        values = [record["p_activity"] for record in reveal(data).values()
                  if record["relation"] == "="]
        pooled.extend(values)
        if endpoint:
            values_by_endpoint[endpoint].extend(values)
    pooled_median = median(pooled)
    medians = {key: median(values) for key, values in values_by_endpoint.items()}

    valid = {row["sample_id"] for row in replay["scores"]["rows"] if row["status"] == "scored"}
    if not valid:
        raise ValueError("No usable model predictions for a matched comparison")
    matched_sample = {"records": {key: record for key, record in sample["records"].items()
                                  if key in valid}}
    endpoint_predictions = {}
    for key, record in matched_sample["records"].items():
        endpoint = endpoint_name(views[record["view_id"]][0])
        endpoint_predictions[key] = medians.get(endpoint, pooled_median)
    methods = {
        "qwen": {key: replay["predictions"][key] for key in matched_sample["records"]},
        "pooled_median": dict.fromkeys(matched_sample["records"], pooled_median),
        "endpoint_median": endpoint_predictions,
    }
    return {
        "schema": "figure4-pilot-matched-v1",
        "panel_sha256": sample["panel_sha256"],
        "sample_seed": seed,
        "eligible_views": len(evaluation_views),
        "fit_views": len(training),
        "fit_exact_records": len(pooled),
        "fit_rule": "Frozen training split excluding every linked group in the full pilot roster",
        "coverage": replay["scores"]["status_counts"],
        "matched_sample_ids": list(matched_sample["records"]),
        "results": {method: score(matched_sample, predictions)
                    for method, predictions in methods.items()},
    }


def plot(result, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from leakage_ablations.plot_offline import finish

    figure, ax = plt.subplots(figsize=(6.7, 4.2), layout="constrained")
    for method, label, color in (
        ("qwen", "Qwen3.6-35B-A3B", "#cf7251"),
        ("pooled_median", "Pooled training median", "#576576"),
        ("endpoint_median", "Assay-specific training median", "#00696f"),
    ):
        errors = sorted(row["absolute_error"] for row in result["results"][method]["rows"]
                        if "absolute_error" in row)
        if not errors:
            raise ValueError("Matched pilot has no usable exact outcomes")
        cdf = [index / len(errors) for index in range(len(errors) + 1)]
        ax.step([0, *errors], cdf, where="post", label=label, color=color, linewidth=2)
    ax.set(xlabel="Absolute error (pActivity units)", ylabel="Cumulative fraction of exact labels",
           xlim=(0, None), ylim=(0, 1.02), title="Figure 4 Qwen development pilot")
    qwen = result["results"]["qwen"]
    ax.text(.98, .29, f"{qwen['exact_scored']} exact predictions across "
            f"{qwen['exact_views_scored']} views", transform=ax.transAxes,
            ha="right", color="#394552", fontsize=9)
    ax.legend(loc="lower right", frameon=False)
    finish(figure, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    captured = json.loads(args.capture.read_text(encoding="utf-8"))
    result = compare(args.panel, captured)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if args.plot:
        plot(result, args.output.with_suffix(""))
    print(json.dumps({"coverage": result["coverage"], "matched_view_macro_mae": {
        name: metrics["exact_view_macro_mae"] for name, metrics in result["results"].items()
    }}))


if __name__ == "__main__":
    main()
