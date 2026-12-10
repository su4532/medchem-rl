"""Prepare Figure 4 development requests and validate saved responses offline."""

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import re

from leakage_ablations.assay_recall import finite_number, read_predictions, score, sha256


PILOT_TARGETS = frozenset({
    "Tyrosine-protein kinase BTK",
    "Cyclin-dependent kinase 9",
    "Serine/threonine-protein kinase pim-1",
    "Serine/threonine-protein kinase PIM",
})
SYSTEM = (
    "Estimate the archived assay endpoint in pActivity units, defined as "
    "-log10(concentration in mol/L). Use the supplied target and structure. "
    'Return one JSON object containing only the numeric key "p_activity".'
)
REQUEST_SCHEMA = "assay-value-recall-requests-v1"
FIGURE4_SCHEMA = "assay-value-recall-paper-five-v1"
FIGURE4_CONTEXT_SCHEMA = "assay-value-recall-paper-five-no-structure-v1"
FIGURE4_FOLLOWUP_SCHEMA = "assay-value-recall-followup-three-v1"
FIGURE4_FOLLOWUP_CONTEXT_SCHEMA = "assay-value-recall-followup-three-no-structure-v1"
CONTEXT_SYSTEM = SYSTEM.replace("Use the supplied target and structure.", "Use the supplied target.")
FIGURE5_SCHEMA = "figure5-paper-five-target-only-v1"
FIGURE4_VIEWS = {
    "PIM kinase — isoform unspecified": "Ki",
    "KIT V654A": "IC50",
    "PARP1": "Ki",
    "Human TLR9": "IC50",
    "Cathepsin S C25S": "IC50",
}
FIGURE4_FOLLOWUP_VIEWS = {"Human PDE10A": "IC50", "Human GSK3B": "EC50", "Human ROR-gamma": "Kd"}
FIGURE4_CONTEXT_BY_STRUCTURE = {
    FIGURE4_SCHEMA: FIGURE4_CONTEXT_SCHEMA,
    FIGURE4_FOLLOWUP_SCHEMA: FIGURE4_FOLLOWUP_CONTEXT_SCHEMA,
}


def sample_digest(sample):
    canonical = json.dumps(sample, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(canonical.encode("utf-8"))


def prepare_requests(panel, sample):
    root = panel.resolve()
    manifest = (root / "manifest.json").read_bytes()
    if sha256(manifest) != sample["panel_sha256"]:
        raise ValueError("Sample and panel manifest hashes differ")

    sample_by_view = defaultdict(list)
    for sample_id, record in sample["records"].items():
        sample_by_view[record["view_id"]].append((sample_id, record["node_id"]))
    jobs = {}
    for row in json.loads(manifest)["environments"]:
        selected = sample_by_view.get(row["environment_id"])
        if row["target"] not in PILOT_TARGETS or not selected:
            continue
        context = row["public_context"]
        endpoint = re.match(
            r"Improve measured (IC50|Ki|Kd|EC50) potency for ",
            context["program_goal"],
        )
        if not endpoint:
            raise ValueError(f"No supported endpoint in view {row['environment_id']}")
        path = (root / row["file"]).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Environment file lies outside the panel")
        blob = path.read_bytes()
        if sha256(blob) != row["sha256"]:
            raise ValueError(f"Environment hash mismatch: {row['environment_id']}")
        environment = json.loads(gzip.decompress(blob))
        if environment["environment_id"] != row["environment_id"]:
            raise ValueError("Environment ID mismatch")
        structures = {node["id"]: node["smiles"] for node in environment["nodes"]}
        for sample_id, node_id in selected:
            content = {
                "target": row["target"],
                "endpoint": endpoint[1],
                "smiles": structures[node_id],
            }
            jobs[sample_id] = [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": json.dumps(content, sort_keys=True)},
            ]
    if not jobs:
        raise ValueError("Sample contains no views selected for the development pilot")
    return {
        "schema": REQUEST_SCHEMA,
        "sample_sha256": sample_digest(sample),
        "requests": dict(sorted(jobs.items())),
    }


def answer_payload(text):
    """Accept one optional Markdown fence and record the response format."""
    stripped = text.strip()
    match = re.fullmatch(r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n```", stripped,
                         flags=re.DOTALL | re.IGNORECASE)
    return (match[1], "fenced_json") if match else (stripped, "unfenced")


def parse_answer(text):
    if not isinstance(text, str):
        return None
    text, _ = answer_payload(text)
    # Preserve pairs so an object with duplicate keys cannot masquerade as valid.
    try:
        answer = json.loads(text, object_pairs_hook=tuple)
    except ValueError:
        return None
    if not isinstance(answer, tuple) or len(answer) != 1:
        return None
    key, value = answer[0]
    return value if key == "p_activity" and finite_number(value) else None


def capture(requests, raw, sample):
    """Preserve response text and score only requests included in the pilot."""
    allowed = {REQUEST_SCHEMA, *FIGURE4_CONTEXT_BY_STRUCTURE, *FIGURE4_CONTEXT_BY_STRUCTURE.values()}
    if requests.get("schema") not in allowed or not isinstance(raw, dict):
        raise ValueError("Expected a request bundle and an object of raw responses")
    if requests.get("sample_sha256") != sample_digest(sample):
        raise ValueError("Request bundle was prepared from a different sample")
    ids = requests["requests"].keys()
    if raw.keys() - ids or ids - sample["records"].keys():
        raise ValueError("Unknown sample ID in request or response files")
    if any(not isinstance(value, str) for value in raw.values()):
        raise ValueError("Raw responses must be saved as text")
    predictions = {key: parse_answer(text) for key, text in raw.items()}
    pilot_sample = {"records": {key: sample["records"][key] for key in ids}}
    return {
        "schema": "assay-value-recall-capture-v1",
        "raw_responses": raw,
        "predictions": predictions,
        "response_formats": {key: answer_payload(text)[1] for key, text in raw.items()},
        "scores": score(pilot_sample, predictions),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--panel", type=Path, required=True)
    collect = commands.add_parser("capture")
    collect.add_argument("--requests", type=Path, required=True)
    collect.add_argument("--responses", type=Path, required=True)
    for command in (prep, collect):
        command.add_argument("--sample-private", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sample = json.loads(args.sample_private.read_text(encoding="utf-8"))
    if args.command == "prepare":
        result = prepare_requests(args.panel, sample)
    else:
        requests = json.loads(args.requests.read_text(encoding="utf-8"))
        result = capture(requests, read_predictions(args.responses), sample)
    serialized = json.dumps(result, allow_nan=False, indent=2) + "\n"
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(serialized)


if __name__ == "__main__":
    main()
