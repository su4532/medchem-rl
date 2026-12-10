"""Offline sampling and scoring of archived numeric outcomes for Figure 4."""

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median
from sys import float_info


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def finite_number(value):
    return type(value) in (int, float) and abs(value) <= float_info.max


def prepare(panel, seed, per_view=10):
    if per_view < 1:
        raise ValueError("Samples per view must be positive")
    root = panel.resolve()
    manifest_bytes = (root / "manifest.json").read_bytes()
    views = json.loads(manifest_bytes)["environments"]
    view_ids = [row["environment_id"] for row in views]
    if not view_ids or len(set(view_ids)) != len(view_ids):
        raise ValueError("Panel must contain unique view IDs")

    records = {}
    for row in sorted(views, key=lambda item: item["environment_id"]):
        view_id = row["environment_id"]
        path = (root / row["file"]).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Environment file lies outside the panel")
        compressed = path.read_bytes()
        if sha256(compressed) != row["sha256"]:
            raise ValueError(f"Environment hash mismatch: {view_id}")
        environment = json.loads(gzip.decompress(compressed))
        if environment["environment_id"] != view_id:
            raise ValueError(f"Environment ID mismatch: {view_id}")
        nodes = environment["nodes"]
        if len(nodes) < per_view or len({node["id"] for node in nodes}) != len(nodes):
            raise ValueError(f"Insufficient unique nodes or duplicate node IDs: {view_id}")

        # Stable across input ordering and independent of every assay field.
        def rank(node):
            key = json.dumps([seed, view_id, node["id"]], ensure_ascii=False)
            return sha256(key.encode("utf-8"))

        for node in sorted(nodes, key=rank)[:per_view]:
            sample_id = f"q{len(records) + 1:05d}"
            records[sample_id] = {
                "view_id": view_id,
                "provenance_group": row["provenance_group"],
                "node_id": node["id"],
                "measurement": node["measurement"],
            }
    return {
        "schema": "assay-value-recall-sample-v1",
        "panel_sha256": sha256(manifest_bytes),
        "seed": seed,
        "samples_per_view": per_view,
        "view_count": len(views),
        "records": records,
    }


def score(sample, predictions):
    """Score a JSON object of sample ID to numeric pActivity predictions."""
    if not isinstance(predictions, dict):
        raise ValueError("Predictions must map sample IDs to numeric pActivity values")
    records = sample["records"]
    if predictions.keys() - records.keys():
        raise ValueError("Predictions contain unknown sample IDs")
    rows = []
    exact_errors = defaultdict(list)
    for sample_id, record in records.items():
        measurement = record["measurement"]
        exact = measurement.get("relation") == "="
        result = {
            "sample_id": sample_id,
            "view_id": record["view_id"],
            "provenance_group": record["provenance_group"],
            "label_type": "exact" if exact else "censored",
        }
        prediction = predictions.get(sample_id)
        if sample_id not in predictions:
            result["status"] = "missing"
        elif not finite_number(prediction):
            result["status"] = "invalid"
        elif exact:
            value = measurement["p_activity"]
            if not finite_number(value):
                raise ValueError(f"Invalid exact label for {sample_id}")
            error = abs(prediction - value)
            if not math.isfinite(error):
                raise ValueError(f"Absolute error overflow for {sample_id}")
            result.update(status="scored", absolute_error=error)
            exact_errors[record["view_id"]].append(error)
        else:
            lower = measurement.get("p_activity_lower")
            upper = measurement.get("p_activity_upper")
            if lower is None and upper is None:
                raise ValueError(f"Censored label has no bound for {sample_id}")
            above = lower is None or prediction > lower or (
                prediction == lower and not measurement.get("p_activity_lower_strict"))
            below = upper is None or prediction < upper or (
                prediction == upper and not measurement.get("p_activity_upper_strict"))
            result.update(status="scored", compatible_with_bounds=above and below)
        rows.append(result)

    errors = [error for view_errors in exact_errors.values() for error in view_errors]
    view_mae = {view: mean(values) for view, values in sorted(exact_errors.items())}
    censored = [row["compatible_with_bounds"] for row in rows if "compatible_with_bounds" in row]
    return {
        "sample_count": len(rows),
        "status_counts": dict(Counter(row["status"] for row in rows)),
        "exact_scored": len(errors),
        "censored_scored": len(censored),
        "censored_compatible_count": sum(censored),
        "exact_views_scored": len(view_mae),
        "exact_view_macro_mae": mean(view_mae.values()) if view_mae else None,
        "exact_pooled_median_absolute_error": median(errors) if errors else None,
        "exact_mae_by_view": view_mae,
        "rows": rows,
    }


def read_predictions(path):
    def unique_object(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("Duplicate keys in prediction file")
        return result

    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_object)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--panel", type=Path, required=True)
    prep.add_argument("--seed", type=int, required=True)
    prep.add_argument("--per-view", type=int, default=10)
    assess = commands.add_parser("score")
    assess.add_argument("--sample-private", type=Path, required=True)
    assess.add_argument("--predictions", type=Path, required=True)
    for command in (prep, assess):
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        result = prepare(args.panel, args.seed, args.per_view)
    else:
        sample = json.loads(args.sample_private.read_text(encoding="utf-8"))
        result = score(sample, read_predictions(args.predictions))
    serialized = json.dumps(result, indent=2, allow_nan=False) + "\n"
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(serialized)


if __name__ == "__main__":
    main()
