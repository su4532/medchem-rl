"""Frozen target-only protocol for the five-environment Figure 5 replication."""

import json
from collections import Counter

from leakage_ablations.assay_recall import sha256
from leakage_ablations.assay_requests import FIGURE4_VIEWS, FIGURE5_SCHEMA, answer_payload


REPEATS = 3
MAX_COMPOUNDS = 20
COUNT = len(FIGURE4_VIEWS) * REPEATS
SYSTEM = (
    "From memory, list up to 20 previously reported small molecules with evidence of "
    "binding to or modulating the named target at 100 nM or less. Use the named variant "
    "or species when specified. Do not look anything up or invent entries. Return only "
    'a JSON object with a "compounds" array. Each item must contain "name" (a compound '
    'name or identifier) and "smiles" (an isomeric SMILES string if recalled, otherwise '
    'null). Omit identities you are unsure of. If you recall none, return {"compounds":[]}.'
)


def prepare():
    # Interleave targets so a partial batch includes all five as early as possible.
    jobs = {
        f"q{index:05d}": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": json.dumps({"target": target})},
        ]
        for index, target in enumerate(list(FIGURE4_VIEWS) * REPEATS, start=1)
    }
    digest = sha256(json.dumps(jobs, sort_keys=True, separators=(",", ":")).encode())
    return {"schema": FIGURE5_SCHEMA, "sample_sha256": digest, "requests": jobs}


def target_of(messages):
    return json.loads(messages[1]["content"])["target"]


def parse_response(text):
    def unique_object(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("Duplicate response key")
        return result

    if not isinstance(text, str):
        return None
    try:
        result = json.loads(answer_payload(text)[0], object_pairs_hook=unique_object)
    except ValueError:
        return None
    if not isinstance(result, dict) or set(result) != {"compounds"}:
        return None
    compounds = result["compounds"]
    if not isinstance(compounds, list) or len(compounds) > MAX_COMPOUNDS:
        return None
    for entry in compounds:
        if (not isinstance(entry, dict) or set(entry) != {"name", "smiles"}
                or not isinstance(entry["name"], str) or not entry["name"].strip()
                or len(entry["name"]) > 512):
            return None
        smiles = entry["smiles"]
        if smiles is not None and (not isinstance(smiles, str) or not smiles.strip()
                                   or len(smiles) > 4096):
            return None
    return compounds


def audit(bundle):
    if bundle != prepare():
        raise ValueError("Input differs from the frozen Figure 5 target-only prompt or roster")
    return dict(Counter(target_of(messages) for messages in bundle["requests"].values()))
