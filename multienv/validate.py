"""Offline validation against all ten actual datasets; no model or service calls."""
from __future__ import annotations

import argparse
import copy
import json
import math
from collections import Counter, deque
from pathlib import Path

from .data import digest, fingerprint, save
from .environment import Episode


def action(ep, kind, **kwargs):
    return ep.step(dict(action=kind, rationale="Validate a legal assay transition.", **kwargs))


def shortest_path(adj, source, target):
    parent, queue = {source: None}, deque([source])
    while queue:
        node = queue.popleft()
        if node == target:
            path = []
            while node is not None:
                path.append(node)
                node = parent[node]
            return path[::-1]
        for nxt in sorted(adj[node]):
            if nxt not in parent:
                parent[nxt] = node
                queue.append(nxt)
    raise ValueError("Oracle target not reachable")


def paired_world(data):
    variant = copy.deepcopy(data)
    for node in variant["nodes"]:
        if node["id"] == variant["start_id"]:
            continue
        for field in ("p_activity", "p_activity_lower", "p_activity_upper"):
            if node["measurement"].get(field) is not None:
                node["measurement"][field] += 12
    for endpoint in variant["endpoints"].values():
        for number, (_, records) in enumerate(sorted(endpoint["measurements"].items()), 1):
            for record in records:
                if record.get("canonical_numeric"):
                    record["canonical_numeric"]["value"] += number * 10000
                record["raw_value"] = "PRIVATE-OUTCOME-CANARY"
    a, b = Episode(data), Episode(variant)
    if a.observation() != b.observation():
        raise AssertionError("Unpurchased outcomes changed initial observations")
    if dict(a.observation(), leak=a.fingerprint) == dict(b.observation(), leak=b.fingerprint):
        raise AssertionError("Positive leakage control was not detected")
    for ep in (a, b):
        action(ep, "choose_mode", mode="potency")
    if a.observation() != b.observation():
        raise AssertionError("Unpurchased outcomes changed branch options")
    choice = a.branch_options()[0]
    for ep in (a, b):
        action(ep, "branch", branch_compound_id=choice["compound_id"], exact_jumps=choice["available_exact_jumps"][0])
    if a.observation() != b.observation():
        raise AssertionError("Unpurchased outcomes changed candidate lists")
    cid = a.observation()["available_choices"][0]["compound_id"]
    for ep in (a, b):
        action(ep, "assay_potency", compound_id=cid)
    if a.observation() == b.observation():
        raise AssertionError("Purchased variant outcome was not delivered")
    return dict(initial_branch_and_selection_invariant=True, deliberately_leaky_control_detected=True,
                purchased_outcome_changes_observation=True)


def run(panel, output):
    panel = Path(panel)
    manifest = json.loads((panel / "manifest.private.json").read_text())
    code_matches = all(digest(Path(__file__).parent / name) == expected
                       for name, expected in manifest["code_sha256"].items())
    if not code_matches:
        raise ValueError("Implementation changed after panel preparation; build a new panel")
    results = []
    for row in manifest["environments"]:
        path = panel / row["file"]
        if digest(path) != row["file_sha256"]:
            raise ValueError("Panel file hash mismatch")
        data = json.loads(path.read_text())
        if fingerprint(data) != row["sha256"]:
            raise ValueError("Canonical environment hash mismatch")
        ep = Episode(data)
        score = ep.evaluate()
        if score["joint_objective_status"] != row["joint_status"]:
            raise ValueError("Prepared and runtime joint classifications disagree")
        leakage = paired_world(data)
        transitions = 0
        if ep.joint:
            target = min(ep.joint, key=lambda n: (ep.distances(ep.start_id)[n], n))
            path_nodes = shortest_path(ep.adj, ep.start_id, target)
            needed = math.ceil((len(path_nodes)-1)/3) + len(ep.objectives)
            if needed > ep.budget - 1:
                raise AssertionError("Certified panel objective cannot fit the declared budget")
            position = 0
            while position < len(path_nodes)-1:
                nxt = min(position+3, len(path_nodes)-1)
                action(ep, "choose_mode", mode="potency")
                action(ep, "branch", branch_compound_id=ep.to_id[path_nodes[position]], exact_jumps=nxt-position)
                action(ep, "assay_potency", compound_id=ep.to_id[path_nodes[nxt]])
                transitions += 1
                position = nxt
            for objective in ep.objectives:
                action(ep, "choose_mode", mode="endpoint")
                action(ep, "assay_endpoint", compound_id=ep.to_id[target], endpoint_id=objective["endpoint_id"])
                transitions += 1
            if not ep.evaluate()["joint_success"]:
                raise AssertionError("Oracle purchases did not recover the certified qualifier")
        elif score["reward"] is not None:
            raise AssertionError("A null objective was silently scored as failure")
        restored = Episode.restore(data, json.loads(json.dumps(ep.state())))
        if restored.observation() != ep.observation() or restored.evaluate() != ep.evaluate():
            raise AssertionError("Disk state replay mismatch")
        results.append(dict(environment_id=row["environment_id"], joint_status=score["joint_objective_status"],
            certified_joint_compounds=len(ep.joint), possible_joint_compounds=len(ep.joint_possible),
            oracle_success=ep.evaluate()["joint_success"] if ep.joint else None,
            executed_assays=transitions, replay="PASS", paired_world=leakage))
    report = dict(status="PASS", environments=len(results), stratum_counts=dict(Counter(r["stratum"] for r in manifest["environments"])),
        joint_status_counts=dict(Counter(r["joint_status"] for r in results)),
        oracle_successes=sum(r["oracle_success"] is True for r in results),
        executed_assay_transitions=sum(r["executed_assays"] for r in results),
        code_hashes_match_manifest=code_matches,
        model_calls=0, results=results,
        limitations="Paired-world checks test implemented outcome disclosure; they do not establish removal of historical coverage cues, dataset selection bias, or pretraining contamination. Null/unresolved cases are diagnostic, not zero-reward policy evaluations.")
    save(output, report)
    print(json.dumps({k:v for k,v in report.items() if k != "results"}, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--panel", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    run(args.panel, args.output)
