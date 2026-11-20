"""Build three bounded, exact-result draft environments from staged source rows.

This deliberately fails on unresolved replicates or bounds. Censored observations
remain in other staged pools; they are not silently point-imputed or filtered out.
The production catalog and its frozen builder are not changed.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path

from mine_sources import PROJECT, save
sys.path.insert(0, str(PROJECT / "pilot"))
from medchem_env.graph import graph_metrics
from medchem_env.runtime import MeasuredPool


INPUTS = [
    ("chembl2364335_chembl2364493_ec50", "CHEMBL2364335_CHEMBL2364493_EC50_fixed_core_0", "CHEMBL_ACTIVITY:"),
    ("pubchem_aid_652212_ic50", "pubchem_652212_fixed_core_0", ""),
    ("pubchem_aid_652212_ic50", "pubchem_652212_fixed_core_1", ""),
]


def build(root, pool_name, graph_name, prefix):
    pool_path = root / "staged_pools" / f"{pool_name}.json"
    graph_path = root / "graphs" / f"{graph_name}.json"
    pool = json.loads(pool_path.read_text())
    graph = json.loads(graph_path.read_text())
    rows = {r["id"]: r for r in pool["records"]}
    assert len(rows) == len(pool["records"])
    for node in graph["nodes"]:
        originals = [rows[prefix + source_id] for source_id in node["source_ids"]]
        if len(originals) != 1 or originals[0]["relation"] != "=" or not originals[0]["exact"]:
            raise ValueError("Draft requires one explicit point-result source record per structure")
        r = originals[0]
        node["measurement"] = {"p_activity": r["p_activity"], "relation": "=", "p_activity_lower": None,
                               "p_activity_upper": None, "p_activity_lower_strict": False, "p_activity_upper_strict": False,
                               "endpoint": r["endpoint"], "original_value": r["value"], "original_unit": r["unit"],
                               "source_compound_id": r["source_compound_id"], "source_url": r["source_url"],
                               "aggregation": "single reported source point result", "source_records": originals}
    metrics = graph_metrics(graph["nodes"], graph["edges"])
    if len(metrics["components"]) != 1:
        raise ValueError("Draft input must be connected")
    ids = [n["id"] for n in graph["nodes"]]
    starts = [metrics["components"][0]["structure_only_peripheral_root"]]
    starts += [n for n in sorted(ids, key=lambda n: hashlib.sha256(("start:" + n).encode()).hexdigest()) if n not in starts][:4]
    metadata = copy.deepcopy(pool["metadata"])
    metadata.update(title=metadata["target"] + " / " + metadata["endpoint"], source_type=pool["source"],
                    source_pool_id=pool["pool_id"], source_metadata=copy.deepcopy(pool["metadata"]),
                    objective="Improve best observed experimental pActivity within the archived pool",
                    program_group=metadata.get("provenance_split_group", metadata["document"]), chronology_status="unknown; synthetic graph replay",
                    qualification="draft_not_in_production_catalog; source_overlap_and_source_quality_review_pending",
                    graph_rules=graph["rules"], series_audit=graph["series_audit"],
                    source_pool_sha256=hashlib.sha256(pool_path.read_bytes()).hexdigest(),
                    source_graph_sha256=hashlib.sha256(graph_path.read_bytes()).hexdigest(),
                    known_limitations=["Source registration is not independent verification of underlying experiments.",
                                       "No historical decision order is established.",
                                       "Cross-database study/measurement overlap remains unadjudicated."])
    if prefix:
        metadata["known_limitations"].append("GSK supplement selects compounds active in at least four tests with SD <=0.5; this omits campaign failures.")
    env = {"schema_version": "1.0", "environment_id": "draft_" + graph_name,
           "metadata": metadata, "nodes": graph["nodes"], "edges": graph["edges"], "starts": starts}
    MeasuredPool(env)
    path = root / "draft_environments" / f"{env['environment_id']}.json"
    save(path, env)
    return {"environment_id": env["environment_id"], "file": str(path.resolve()),
            "nodes": len(ids), "edges": len(graph["edges"]), "diameter": metrics["components"][0]["diameter"],
            "source_pool": pool_name, "status": metadata["qualification"]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    args = p.parse_args()
    rows = [build(args.run, *item) for item in INPUTS]
    save(args.run / "draft_environment_manifest.json", rows)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
