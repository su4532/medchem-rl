"""Revalidate the 24 reserved source groups using the original admission checks.

Adapted from frontier_prepare.py; original evaluation panel is untouched.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import platform
import sys
from pathlib import Path

import networkx as nx
import rdkit

from context import generate, GENERATOR_VERSION
from menu import ROOT, VERSION, CONTEXT_SCHEMA, MeasuredPool, MenuEpisode
from benchmark import save, digest

BASE = ROOT / "bindingdb_campaigns"
sys.path.insert(0, str(BASE / "src"))
from audit_evidence import resolve_audit
from catalog_environments import reward_resolution, source_holds, QUAL_FIELDS
from catalog_qualifications import load_source_validation, source_validation

SEED = 20261106
CRITERIA = {"min_nodes": 150, "min_exact_fraction": 0.8, "min_diameter": 8,
            "min_pactivity_range": 1.0, "min_distinct_exact_values": 6}


def prepare(output):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    evaluation_path = ROOT / "harness/frontier100-q75-triplicate-20261109/manifest.private.json"
    admission_path = ROOT / "harness/frontier100-q75-state-20261109/admission.json"
    evaluation = json.loads(evaluation_path.read_text())
    admission = json.loads(admission_path.read_text())
    reserved = admission["group_sampling_order"][100:]
    evaluation_groups = {r["provenance_group"] for r in evaluation["environments"].values()}
    evaluation_targets = {r["target"] for r in evaluation["environments"].values()}
    pins = {}

    def pin(path, expected=None):
        path = Path(path).resolve()
        value = digest(path)
        if expected is not None and value != expected:
            raise ValueError("Evidence hash changed: " + str(path))
        pins[str(path)] = value
        return value

    pin(evaluation_path); pin(admission_path)
    census_path = ROOT / "research/2026-10-28-proposal/campaign_counts.json"
    census = json.loads(census_path.read_text())
    pin(census_path)
    prov_path = BASE / "reports/provenance_groups.json"
    prov = json.loads(prov_path.read_text()); pin(prov_path)
    groups = {g["group_id"]: g for g in prov["groups"]}
    hold_path = BASE / "reports/catalog_source_review_overrides.json"
    holds = json.loads(hold_path.read_text())["holds"]; pin(hold_path)
    source_evidence, source_files = load_source_validation(BASE)
    for item in source_files:
        pin(BASE / item["file"], item["sha256"])
    candidates = [r for r in census["environments"] if r["environment_id"] in reserved and r["nodes"] >= CRITERIA["min_nodes"]
                  and r["diameter"] >= CRITERIA["min_diameter"]
                  and r["exact_nodes"] / r["nodes"] >= CRITERIA["min_exact_fraction"]
                  and r["saved_independent_audit_status"] == "passed"]
    eligible, rejected = [], []
    for row in sorted(candidates, key=lambda r: r["environment_id"]):
        try:
            eid, pid = row["environment_id"], row["pool_id"]
            ep = BASE / row["file"]
            if digest(ep) != row["sha256"]:
                raise ValueError("Environment changed since candidate census")
            env = json.loads(ep.read_text())
            rp = BASE / "reports/pool_builds" / (pid + ".json")
            report = json.loads(rp.read_text())
            pp = BASE / report["input_file"]
            pool = json.loads(pp.read_text())
            resolution = resolve_audit(BASE, environment_file=row["file"],
                pool_file=report["input_file"], report_file=str(rp.relative_to(BASE)),
                audit_file=f"audits/chemistry/full/{eid}.validation.json")
            if resolution["mode"] != "canonical":
                raise ValueError("This panel requires a canonical all-section passing audit")
            group_id = prov["pool_id_to_group"][pid]
            if group_id in evaluation_groups:
                raise ValueError("Development/evaluation group overlap")
            if group_id != row["provenance_group"]:
                raise ValueError("Provenance group changed")
            meta = pool["metadata"]
            if not meta.get("assay_key") or "missing_assay" in meta.get("qualification", ""):
                raise ValueError("Missing assay")
            if source_holds(groups[group_id], holds, meta["assay_key"]):
                raise ValueError("Active source hold")
            source_rows = {r["id"]: r for r in pool["records"]}
            embedded = [r for n in env["nodes"] for r in n["measurement"].get("source_records", [])]
            if len(source_rows) != len(pool["records"]) or any(not n["measurement"].get("source_records") for n in env["nodes"]):
                raise ValueError("Incomplete source coverage")
            if any(source_rows.get(r["id"]) != r or any(r.get(k) for k in QUAL_FIELDS)
                   or r.get("source_adjudication_action") == "quarantine" for r in embedded):
                raise ValueError("Source record mismatch or qualification hold")
            source_check = source_validation(meta, groups[group_id], embedded, source_evidence,
                                            pool_id=pid, pool_sha256=digest(pp))
            if source_check.get("held_rsids_represented") or source_check.get("unmapped_rsids"):
                raise ValueError("Source audit has held or unmapped records")
            values = [n["measurement"]["p_activity"] for n in env["nodes"]
                      if n["measurement"].get("p_activity") is not None]
            if any(not math.isfinite(v) for v in values) or len(values) / len(env["nodes"]) < .8:
                raise ValueError("Insufficient finite exact labels")
            if max(values) - min(values) < CRITERIA["min_pactivity_range"] or reward_resolution(values)["source_review_required"]:
                raise ValueError("Insufficient reward resolution or range")
            graph = nx.Graph()
            graph.add_nodes_from(n["id"] for n in env["nodes"])
            graph.add_edges_from((e["source"], e["target"]) for e in env["edges"])
            if not nx.is_connected(graph):
                raise ValueError("Disconnected graph")
            diameter = nx.diameter(graph, usebounds=True)
            if diameter < CRITERIA["min_diameter"]:
                raise ValueError("Recomputed diameter below threshold")
            context = generate(env["metadata"])
            loaded = MeasuredPool.load(ep)
            id_key = hashlib.sha256(f"frontier100-v1:{SEED}:{eid}".encode()).hexdigest()
            episode = MenuEpisode(loaded, seed=SEED, budget=20, menu_size=8,
                                  id_key=id_key, task_context=context["public"])
            entry = {**row, "path": str(ep), "sha256": digest(ep), "diameter": diameter,
                     "diameter_is_exact": True, "exact_fraction": len(values)/len(env["nodes"]),
                     "pactivity_range": max(values)-min(values), "task_context": context["public"],
                     "context_generation": context["generation"], "audit_resolution": resolution,
                     "source_validation": source_check, "start_id": episode.episode.start_id,
                     "id_key": id_key, "seed": SEED, "initial_menu_size": len(episode.observation()["candidates"])}
            eligible.append(entry)
        except (ValueError, KeyError, OSError, nx.NetworkXException) as exc:
            rejected.append({"environment_id": row["environment_id"], "reason": str(exc)})
        print(json.dumps({"checked": len(eligible)+len(rejected), "eligible": len(eligible)}), flush=True)
    # Select one largest admitted view per current conservative source group.
    representatives = {}
    for row in sorted(eligible, key=lambda r: (-r["nodes"], r["environment_id"])):
        representatives.setdefault(row["provenance_group"], row)
    ordered = sorted(representatives.values(), key=lambda r: hashlib.sha256(
        f"panel-selection:{SEED}:{r['provenance_group']}".encode()).hexdigest())
    save(output / "admission.json", {"criteria": CRITERIA, "candidate_census_sha256": digest(census_path),
        "candidates": len(candidates), "eligible_views": len(eligible), "eligible_groups": len(ordered),
        "rejected": rejected, "group_sampling_order": [r["environment_id"] for r in ordered]})
    if len(ordered) != len(reserved) or len(reserved) != 24:
        raise ValueError("Reserved 24-group development panel failed readmission")
    selected = ordered
    contexts = {r["environment_id"]: {"public": r["task_context"]} for r in selected}
    save(output / "contexts.private.json", contexts); pin(output / "contexts.private.json")
    for row in selected:
        for item in row["audit_resolution"]["evidence"]:
            pin(BASE / item["file"], item["sha256"])
    for name in ("menu.py", "run.py", "context.py", "benchmark.py", "frontier_bo_v2_prepare.py"):
        pin(ROOT / "harness" / name)
    for name in ("audit_evidence.py", "catalog_environments.py", "catalog_qualifications.py"):
        pin(BASE / "src" / name)
    manifest = {"protocol": VERSION, "context_schema": CONTEXT_SCHEMA,
        "context_generator": GENERATOR_VERSION, "task_contexts_path": str(output / "contexts.private.json"),
        "environments": {r["environment_id"]: r for r in selected}, "pins": pins,
        "selection": {"seed": SEED, "criteria": CRITERIA, "environments": len(selected),
                      "provenance_groups": len(selected), "eligible_groups": len(ordered),
                      "role": "development only; original evaluation scores previously seen",
                      "evaluation_group_overlap": 0,
                      "environments_with_evaluation_target_overlap": sum(r["target"] in evaluation_targets for r in selected)},
        "software": {"python": platform.python_version(), "rdkit": rdkit.__version__, "networkx": nx.__version__},
        "limitations": ["Current automated chemistry/measurement/runtime audits; not a complete original drawing audit.",
            "Conservative provenance groups can miss unknown related patent families.",
            "Archived candidate availability and public-source memorization remain possible.",
            "Candidate frame is the pinned saved-graph census, not all conceivable campaigns."]}
    for path, expected in pins.items():
        if digest(path) != expected:
            raise ValueError("Evidence changed during preparation: " + path)
    save(output / "manifest.private.json", manifest)
    save(output / "panel_summary.json", {"environments": len(selected), "groups": len(selected),
        "nodes_range": [min(r["nodes"] for r in selected), max(r["nodes"] for r in selected)],
        "diameter_range": [min(r["diameter"] for r in selected), max(r["diameter"] for r in selected)],
        "sources": dict(collections.Counter(r["source"] for r in selected)),
        "targets": len({r["target"] for r in selected}), "total_compounds": sum(r["nodes"] for r in selected)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    prepare(parser.parse_args().output)
