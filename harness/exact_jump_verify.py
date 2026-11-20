"""Offline deterministic replay verifier for an exact-jump pilot directory."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path

from benchmark import save
from exact_jump_protocol import (
    ExactJumpEpisode, InvalidToolCall, branch_decision, branch_public, fingerprint,
    render_input, selection_decision, selection_public,
)


def load(path):
    return json.loads(path.read_text())


def same(actual, expected, label):
    if actual != expected:
        raise AssertionError(label)


def verify_episode(directory, row):
    ep = ExactJumpEpisode(row)
    history = []
    verified_stages = 0
    observed_failure = None

    for cycle_dir in sorted(directory.glob("cycle-*")):
        branch_dir = cycle_dir / "branch"
        if not (branch_dir / "input.json").exists():
            break
        branch_input = branch_public(ep, history)
        same(load(branch_dir / "input.json"), branch_input, f"{branch_dir}: branch input")
        same((branch_dir / "input.txt").read_text(), render_input(branch_input),
             f"{branch_dir}: rendered branch input")
        if not (branch_dir / "response.json").exists():
            break
        branch_response = load(branch_dir / "response.json")
        try:
            branch = branch_decision(branch_response["calls"], ep)
        except InvalidToolCall as exc:
            failure_path = branch_dir / "protocol-failure.json"
            if not failure_path.exists():
                raise AssertionError(f"{branch_dir}: invalid call lacks failure record") from exc
            failure = load(failure_path)
            same(failure["message"], str(exc), f"{branch_dir}: failure message")
            observed_failure = failure
            verified_stages += 1
            break

        record = load(branch_dir / "transition.private.json")
        same(record["input_sha256"], fingerprint(branch_input), f"{branch_dir}: input hash")
        same(record["response_sha256"], fingerprint(branch_response), f"{branch_dir}: response hash")
        same(record["decision"], branch, f"{branch_dir}: branch decision")
        verified_stages += 1
        if branch["tool"] == "stop":
            ep.stop()
            same(record["transition"], {"action": "STOP", "observation": ep.observation()},
                 f"{branch_dir}: stop transition")
            break
        same(record["candidate_count"],
             len(ep.candidates(branch["branch_compound_id"], branch["exact_jumps"])),
             f"{branch_dir}: candidate count")

        selection_dir = cycle_dir / "selection"
        selection_input = selection_public(ep, history, branch)
        same(load(selection_dir / "input.json"), selection_input,
             f"{selection_dir}: selection input")
        same((selection_dir / "input.txt").read_text(), render_input(selection_input),
             f"{selection_dir}: rendered selection input")
        if not (selection_dir / "response.json").exists():
            break
        selection_response = load(selection_dir / "response.json")
        try:
            selected = selection_decision(selection_response["calls"], ep, branch)
        except InvalidToolCall as exc:
            failure_path = selection_dir / "protocol-failure.json"
            if not failure_path.exists():
                raise AssertionError(f"{selection_dir}: invalid call lacks failure record") from exc
            failure = load(failure_path)
            same(failure["message"], str(exc), f"{selection_dir}: failure message")
            observed_failure = failure
            verified_stages += 1
            break

        before = len(ep.measured)
        transition = ep.assay(branch["branch_compound_id"], branch["exact_jumps"],
                              selected["compound_id"])
        if len(ep.measured) != before + 1:
            raise AssertionError(f"{selection_dir}: assay measured more than one endpoint")
        record = load(selection_dir / "transition.private.json")
        same(record["input_sha256"], fingerprint(selection_input), f"{selection_dir}: input hash")
        same(record["response_sha256"], fingerprint(selection_response),
             f"{selection_dir}: response hash")
        same(record["decision"], selected, f"{selection_dir}: selection decision")
        same(record["transition"], transition, f"{selection_dir}: assay transition")
        history.append({
            "compound_id": selected["compound_id"],
            "branch_compound_id": branch["branch_compound_id"],
            "exact_jumps": branch["exact_jumps"],
            "branch_rationale": branch["rationale"],
            "selection_rationale": selected["rationale"],
        })
        verified_stages += 1

    evaluation_path = directory / "evaluation.private.json"
    if evaluation_path.exists():
        saved = load(evaluation_path)
        metrics = ep.evaluation()
        metrics["model_decisions"] = saved["metrics"]["model_decisions"]
        if saved["status"] == "complete":
            metrics["jump_counts"] = dict(Counter(str(item["exact_jumps"]) for item in history))
            same(saved["history"], history, f"{directory}: history")
        elif saved["status"] == "protocol_failure":
            if observed_failure is None:
                raise AssertionError(f"{directory}: saved protocol failure was not replayed")
            same(saved["failure"], observed_failure, f"{directory}: protocol failure")
        same(saved["metrics"], metrics, f"{directory}: metrics")
        status = saved["status"]
    elif (directory / "infrastructure-interruption.json").exists():
        status = "interrupted"
    else:
        status = "started"
    return {"status": status, "verified_stages": verified_stages,
            "replayed_assays": len(history)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    config = load(root / "configuration.json")
    rows = load(root / "manifest.private.json")["environments"]
    results = {}
    failures = {}
    for model in config["models"]:
        for environment_id, row in rows.items():
            directory = root / "episodes" / model / environment_id
            key = f"{model}/{environment_id}"
            if not directory.exists():
                results[key] = {"status": "pending", "verified_stages": 0,
                                "replayed_assays": 0}
                continue
            try:
                results[key] = verify_episode(directory, row)
            except Exception as exc:
                failures[key] = {"error_type": type(exc).__name__, "message": str(exc)}
    report = {
        "status": "PASS" if not failures else "FAIL",
        "verified_at": datetime.now(timezone.utc).isoformat(),
        "protocol": config["protocol"],
        "episodes": results,
        "failures": failures,
        "claims": [
            "Every saved public input and rendered prompt reproduces from prior measured history.",
            "Every completed assay selects an allowed endpoint at the committed exact shortest-path distance.",
            "Each completed assay appends exactly one endpoint; intermediate path nodes remain unmeasured.",
            "Saved transition and evaluation records reproduce without model inference.",
        ],
    }
    save(root / "replay-verification.json", report)
    print(json.dumps(report))
    raise SystemExit(0 if not failures else 1)


if __name__ == "__main__":
    main()
