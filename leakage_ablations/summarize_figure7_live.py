"""Summarize saved Figure 7 rollout coverage and complete matched pairs."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean

from leakage_ablations.assay_run import write_json
from leakage_ablations.figure7_live import MODEL, VIEW_SPECS


CONDITIONS = {
    "real": ("real_feedback",),
    "shuffled": ("shuffled_world", "misleading_feedback"),
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def inspect(folder, condition, budget):
    result_file = folder / "result.json"
    failed_file = folder / "invalid-action.json"
    if result_file.is_file():
        result = read(result_file)
        if result["feedback_condition"] != condition or result["assay_budget_including_start"] != budget:
            raise ValueError(f"Unexpected condition or budget in {result_file}")
        if result["terminal_reason"] != "budget_exhausted" or result["assays_used"] != budget:
            return {"status": "ended_below_budget", "assays_used": result["assays_used"],
                    "terminal_reason": result["terminal_reason"]}
        scores = result["scores"]
        if set(scores) != set(CONDITIONS[condition]):
            raise ValueError(f"Unexpected score conditions in {result_file}")
        for score in scores.values():
            count, recovered = score["elite_count"], score["elite_recovered"]
            if (not 0 <= recovered <= count or count < 1 or score["measured_distinct"] != budget
                    or abs(score["final_elite_recall_percent"] - 100 * recovered / count) > 1e-9):
                raise ValueError(f"Invalid recall arithmetic in {result_file}")
        return {"status": "completed", "assays_used": budget, "scores": scores}
    if failed_file.is_file():
        failure = read(failed_file)
        if failure["feedback_condition"] != condition or failure["status"] != "invalid_action":
            raise ValueError(f"Unexpected failure record in {failed_file}")
        return {"status": "invalid_action", "assays_used": failure["assays_used"],
                "turn": failure["turn"], "reason": failure["reason"]}
    requests = list(folder.glob("*.request.json"))
    unresolved = sorted(path.name.removesuffix(".request.json") for path in requests
                        if not path.with_name(path.name.replace(".request.json", ".receipt.json")).is_file())
    if unresolved:
        return {"status": "unresolved_provider_attempt", "unresolved_turns": unresolved}
    return {"status": "incomplete" if requests else "not_started"}


def summarize(first, additional):
    views = []
    matched = []
    for index, (view, (_, target, compounds, group)) in enumerate(VIEW_SPECS.items(), start=1):
        folder = first if index == 1 else additional / f"view-{index:02d}.private"
        budget = compounds // 10
        arms = {condition: inspect(folder / condition, condition, budget) for condition in CONDITIONS}
        paired = all(arm["status"] == "completed" for arm in arms.values())
        row = {"view_id": view, "target": target, "provenance_group": group,
               "assay_budget_including_start": budget, "arms": arms,
               "complete_pair": paired}
        if paired:
            real = read(folder / "real/run.json")
            shuffled = read(folder / "shuffled/run.json")
            if real["bundle_sha256"] != shuffled["bundle_sha256"] or any(
                arm["model"] != MODEL for arm in (real, shuffled)
            ):
                raise ValueError(f"Completed conditions do not have matched inputs or model: {view}")
            scores = arms["real"]["scores"] | arms["shuffled"]["scores"]
            if len({score["elite_count"] for score in scores.values()}) != 1:
                raise ValueError(f"Elite count differs across a fixed-permutation pair: {view}")
            recalls = {condition: value["final_elite_recall_percent"]
                       for condition, value in scores.items()}
            row["recall_percent"] = recalls
            row["change_vs_real_pp"] = {
                condition: recalls[condition] - recalls["real_feedback"]
                for condition in CONDITIONS["shuffled"]
            }
            matched.append(row)
        views.append(row)
    return {
        "schema": "figure7-qwen-matched-summary-v1",
        "planned_pairs": len(views), "complete_pairs": len(matched),
        "rollout_status_counts": dict(Counter(arm["status"] for row in views for arm in row["arms"].values())),
        "complete_pair_mean_recall_percent": (
            {condition: mean(row["recall_percent"][condition] for row in matched)
             for condition in ("real_feedback", "shuffled_world", "misleading_feedback")} if matched else None
        ),
        "complete_pair_mean_change_pp": (
            {condition: mean(row["change_vs_real_pp"][condition] for row in matched)
             for condition in CONDITIONS["shuffled"]} if matched else None
        ),
        "views": views,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", type=Path, required=True)
    parser.add_argument("--additional", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = summarize(args.first, args.additional)
    write_json(args.output, summary)
    print(json.dumps({key: value for key, value in summary.items() if key != "views"}, indent=2))


if __name__ == "__main__":
    main()
