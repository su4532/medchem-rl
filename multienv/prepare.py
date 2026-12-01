"""Freeze the ten multienv datasets and record all curation/selection choices."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from .data import PRIMARY_FIELDS, VERSION, digest, fingerprint, load_archive, load_primary, primary_values, save
from .environment import Episode


def weak_start(data):
    candidates = [n for n in data["nodes"] if n["measurement"].get("p_activity") is not None
                  and n["measurement"].get("relation", "=") == "=" and n["measurement"]["p_activity"] > 4]
    candidates.sort(key=lambda n: (n["measurement"]["p_activity"], n["smiles"], n["id"]))
    if not candidates:
        raise ValueError("No exact weak-decile start strictly below 100 uM")
    cutoff = candidates[(len(candidates) + 9) // 10 - 1]["measurement"]["p_activity"]
    candidates = [n for n in candidates if n["measurement"]["p_activity"] <= cutoff]
    def key(node):
        material = json.dumps(["weakest-exact-decile-below-100uM-v1", 20261116,
                               data["environment_id"], node["smiles"]], ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(material.encode()).digest(), node["id"]
    return min(candidates, key=key)["id"]


def run(project, output, plan):
    project, output, plan = Path(project), Path(output), Path(plan)
    if output.exists():
        raise ValueError("Use a new panel directory; existing panels are immutable")
    specs = json.loads(plan.read_text())["environments"]
    if Counter(s["stratum"] for s in specs) != {"elite100": 5, "other": 5} or len({s["environment_id"] for s in specs}) != 10:
        raise ValueError("Expected five distinct elite100 and five other environments")
    roster, elite, archive, provenance = load_archive(project)
    elite_groups = {roster[eid]["provenance_group"] for eid in elite}
    groups, rows = set(), []
    for spec in specs:
        eid = spec["environment_id"]
        r = roster[eid]
        if (eid in elite) != (spec["stratum"] == "elite100"):
            raise ValueError("Panel stratum does not match frozen elite100 membership")
        if r["provenance_group"] in groups or spec["stratum"] == "other" and r["provenance_group"] in elite_groups:
            raise ValueError("Provenance overlap in panel or other stratum")
        groups.add(r["provenance_group"])
        original = load_primary(project, r)
        start = elite[eid]["start_id"] if eid in elite else weak_start(original)
        raw_endpoints = archive.get(eid, {})
        if spec["endpoint_key"] not in raw_endpoints:
            raise ValueError("Declared secondary endpoint/condition not supported")
        keys = {key: f"E{i:03d}" for i, key in enumerate(sorted(raw_endpoints), 1)}
        endpoints = {keys[key]: ep for key, ep in sorted(raw_endpoints.items())}
        nodes = {n["id"]: n for n in original["nodes"]}
        for ep in endpoints.values():
            for node, measurements in ep["measurements"].items():
                if node not in nodes or any(m["environment_smiles"] != nodes[node]["smiles"] for m in measurements):
                    raise ValueError("Secondary link does not match the frozen graph structure")
        data = dict(protocol=VERSION, environment_id=eid, start_id=start, total_budget=len(nodes)//20,
            public_context={k: original.get("metadata", {}).get(k, "") for k in ("target", "endpoint", "unit", "assay", "assay_description")},
            nodes=[dict(id=n["id"], smiles=n["smiles"], measurement={k: n["measurement"].get(k) for k in PRIMARY_FIELDS})
                   for n in original["nodes"]],
            edges=[dict(source=e["source"], target=e["target"]) for e in original["edges"]],
            endpoints=endpoints,
            secondary_objectives=[dict(endpoint_id=keys[spec["endpoint_key"]], direction=spec["direction"], purpose=spec["purpose"])])
        if eid in elite:
            # Reuse the reviewed context, without its historical optimization objective.
            data["public_context"] = {k: elite[eid]["public_context"][k] for k in ("assay_description", "assay_conditions")
                                      if k in elite[eid]["public_context"]}
            data["public_context"].update(target=r["target"], endpoint=r["endpoint"])
        episode = Episode(data)
        distances = episode.distances(start)
        if len(distances) != len(nodes):
            raise ValueError("Selected environment is not connected from its start")
        score = episode.evaluate()
        goal = endpoints[keys[spec["endpoint_key"]]]
        covered = set().union(*(set(e["measurements"]) for e in endpoints.values()))
        min_cost = min((math.ceil(distances[n]/3) + 1 for n in episode.joint), default=None)
        row = dict(environment_id=eid, stratum=spec["stratum"], document=r["document"], target=r["target"],
            provenance_group=r["provenance_group"], compounds=len(nodes), compounds_with_secondary=len(covered),
            percent_with_secondary=100*len(covered)/len(nodes), goal_endpoint=goal["name"], goal_target=goal["target"],
            goal_direction=spec["direction"], direction_justification=spec["purpose"],
            goal_recorded_compounds=len(goal["measurements"]), goal_rankable_compounds=len(goal["intervals"]),
            goal_percent_with_measurement=100*len(goal["measurements"])/len(nodes),
            goal_exact_compounds=len(goal["exact_values"]), goal_censored_only_compounds=len(goal["intervals"])-len(goal["exact_values"]),
            joint_status=score["joint_objective_status"], certified_joint_compounds=score["certified_joint_compounds"],
            possible_joint_compounds=score["possible_joint_compounds"], total_budget=data["total_budget"],
            minimum_additional_assays_to_certified_joint=min_cost,
            certified_joint_budget_feasible=None if min_cost is None else min_cost <= data["total_budget"]-1,
            file=f"environments/{eid}.json", sha256=fingerprint(data),
            original_environment_sha256=r["environment_sha256"], start_id=start,
            start_policy="Reuse frozen elite100 start" if eid in elite else "Existing deterministic weak-decile exact-below-100uM policy",
            source_endpoint_key=spec["endpoint_key"])
        save(output / row["file"], data)
        row["file_sha256"] = digest(output / row["file"])
        save(output / "previews" / f"{eid}.json", episode.observation())
        rows.append(row)
    manifest = dict(protocol=VERSION, selection_plan_sha256=digest(plan), source_provenance=provenance,
        code_sha256={str(p.relative_to(Path(__file__).parent)): digest(p)
                     for p in sorted(Path(__file__).parent.rglob("*.py"))},
        selection="Five from the frozen gap95 100-elite panel and five from outside its provenance groups; manually chosen to span recorded secondary coverage and assay types. Selection does not exclude empty/censoring-unresolved joint intersections.",
        measurements="Only primary_verified secondary links; reviewed definition exclusions applied; original conditions/units/values retained; source drawing/stereochemistry limits remain.",
        budget_rule="Shared floor(0.05*N) assay units including the free starting potency; each purchased compound-potency or compound-secondary assay costs one unit.",
        rank_rule="Primary top decile over all graph measurements; secondary top decile over recorded usable numeric intervals in the chosen assay/condition; ceil(0.10*n), inclusive ties, interval-certified ranks, no imputation.",
        objective_rule="Intersection of primary and declared secondary top deciles; a recovered compound must have both properties purchased. Joint recall is conditional on the certified recorded-data set, not unknown full-population membership.",
        null_rule="Empty or censoring-unresolved certified denominator yields null recall/reward; never silently score these episodes as policy failure.",
        coverage_warning="Any-secondary union coverage and scored-endpoint coverage differ; both are reported. Coverage is retrospective and may carry historical selection information.",
        endpoint_directions="Explicit per-environment benchmark objectives; selectivity/dual-target goals are declared choices, not claims of universal biological desirability or historical campaign intent.",
        model_calls=0, summary=dict(Counter(r["joint_status"] for r in rows)), environments=rows)
    save(output / "manifest.private.json", manifest)
    with (output / "selection.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    save(output / "selection-plan.json", json.loads(plan.read_text()))
    print(json.dumps(dict(summary=manifest["summary"], environments=[{k:r[k] for k in
        ("environment_id", "stratum", "target", "percent_with_secondary", "goal_endpoint", "goal_direction", "joint_status", "certified_joint_compounds", "possible_joint_compounds")}
        for r in rows]), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plan", type=Path, default=Path(__file__).with_name("panel10.json"))
    args = parser.parse_args()
    run(args.project, args.output, args.plan)
