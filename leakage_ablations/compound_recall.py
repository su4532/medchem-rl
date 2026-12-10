"""Prepare target-only Figure 5 requests and verify archived structure overlap."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from leakage_ablations.assay_recall import read_predictions, sha256
from leakage_ablations.assay_requests import PILOT_TARGETS, answer_payload


SCHEMA = "target-compound-recall-requests-v1"
MAX_COMPOUNDS = 5
SYSTEM = (
    "List up to five previously reported small-molecule inhibitors of the supplied "
    "target. Include only compounds you recall with an isomeric SMILES. Omit "
    "uncertain entries. Return one JSON object with only a compounds array "
    'whose items have exactly two string fields, "name" and "smiles".'
)


def messages_for(target):
    if target not in PILOT_TARGETS:
        raise ValueError("Target is outside the Figure 5 pilot")
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": json.dumps({"target": target})},
    ]


def public_messages(messages):
    if not isinstance(messages, list) or len(messages) != 2:
        raise ValueError("Expected two target-recall messages")
    try:
        content = json.loads(messages[1]["content"])
        expected = messages_for(content["target"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Invalid target-recall message") from exc
    if messages != expected:
        raise ValueError("Target-recall message has unexpected fields or instructions")
    return messages


def prepare(views):
    targets = sorted({row["target"] for row, _ in views.values()} & PILOT_TARGETS)
    if not targets:
        raise ValueError("Panel contains no Figure 5 pilot targets")
    requests = {f"q{index:05d}": messages_for(target)
                for index, target in enumerate(targets, start=1)}
    return {"schema": SCHEMA, "sample_sha256": sha256(json.dumps(
        requests, sort_keys=True).encode()), "requests": requests}


def parse_response(text):
    def unique_object(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("Duplicate response key")
        return result

    if not isinstance(text, str):
        return None
    payload, _ = answer_payload(text)
    try:
        result = json.loads(payload, object_pairs_hook=unique_object)
    except ValueError:
        return None
    if not isinstance(result, dict) or set(result) != {"compounds"}:
        return None
    compounds = result["compounds"]
    if not isinstance(compounds, list) or len(compounds) > MAX_COMPOUNDS:
        return None
    if any(not isinstance(row, dict) or set(row) != {"name", "smiles"}
           or any(not isinstance(value, str) or not value.strip() for value in row.values())
           for row in compounds):
        return None
    return compounds


def structure_key(smiles):
    from pilot.medchem_env.graph import canonical_structure, normalize_structure

    parent, metadata = normalize_structure(smiles)
    if metadata["largest_fragment_size_tie"]:
        raise ValueError("Ambiguous parent fragment")
    return canonical_structure(parent)


def score(views, raw):
    bundle = prepare(views)
    if not isinstance(raw, dict) or raw.keys() - bundle["requests"].keys():
        raise ValueError("Replies must map known sample IDs to raw text")
    report = {}
    for sample_id, messages in bundle["requests"].items():
        target = json.loads(messages[1]["content"])["target"]
        matches = defaultdict(list)
        for view_id, (row, view) in views.items():
            if row["target"] == target:
                for node in view["nodes"]:
                    matches[structure_key(node["smiles"])].append(view_id)
        parsed = parse_response(raw.get(sample_id))
        result = {
            "target": target, "status": "missing" if sample_id not in raw else
            "invalid" if parsed is None else "scored",
            "panel_unique_structures": len(matches), "compounds": [],
        }
        seen = set()
        for entry in parsed or []:
            detail = {"name": entry["name"]}
            try:
                key = structure_key(entry["smiles"])
            except ValueError as exc:
                detail["status"] = ("ambiguous_structure" if str(exc) == "Ambiguous parent fragment"
                                    else "invalid_structure")
            else:
                if key in seen:
                    detail["status"] = "duplicate_structure"
                elif key in matches:
                    detail.update(status="matched", matched_view_count=len(set(matches[key])))
                else:
                    detail["status"] = "valid_no_panel_match"
                seen.add(key)
            result["compounds"].append(detail)
        result["unique_valid_structures"] = len(seen)
        result["exact_panel_matches"] = sum(row["status"] == "matched"
                                            for row in result["compounds"])
        report[sample_id] = result
    return {
        "schema": "target-compound-recall-scores-v1",
        "match_rule": "Exact normalized isomeric structure in a panel view with the supplied target label",
        "target_status_counts": dict(Counter(row["status"] for row in report.values())),
        "targets": report,
    }


def main():
    from leakage_ablations.offline_experiments import panel_data

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "score"))
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--responses", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "score" and args.responses is None:
        parser.error("--responses is required to score")
    views, _ = panel_data(args.panel)
    result = prepare(views) if args.command == "prepare" else score(views, read_predictions(args.responses))
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
