"""Freeze three human-curated experimental series for a bounded RL smoke run.

No graph edges or assay outcomes are invented. Stricter source exclusions remove
nodes and their incident edges in separate files; the original pools stay intact.
"""
import copy
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "data"
QUAL = ("structure_qualification", "cross_source_structure_discrepancy",
        "cross_source_discrepancy", "unit_qualification", "source_condition_qualification")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    panel_path = ROOT / "harness/panel-v3.private.json"
    panel = json.loads(panel_path.read_text())
    census_path = ROOT / "research/2026-10-28-proposal/campaign_counts.json"
    census = json.loads(census_path.read_text())
    holds_path = ROOT / "bindingdb_campaigns/reports/catalog_source_review_overrides.json"
    holds = json.loads(holds_path.read_text())["holds"]
    pim_path = ROOT / "bindingdb_campaigns/audits/patent/reward_checks/PIM-record-dispositions.json"
    pim = {str(r["rsid"]): r for r in json.loads(pim_path.read_text())["records"]}
    OUT.mkdir(exist_ok=True)
    result = {"schema": "rl-smoke-data-v1", "environments": {}, "input_hashes": {},
              "qualification": "All attached assay records originate in BindingDB's human-curated patent export. This is not independent experimental replication or a human atom-by-atom re-audit of every structure.",
              "graph_policy": "Existing balanced-menu-v1 edges; source-ambiguity nodes excluded, no new edges."}
    for path in (panel_path, census_path, holds_path, pim_path):
        result["input_hashes"][str(path.relative_to(ROOT))] = digest(path)
    for name in ("pim1", "cdk9", "p2x3"):
        entry = panel["environments"][name]
        path = Path(entry["path"])
        assert digest(path) == entry["sha256"]
        env = json.loads(path.read_text())
        rec = next(e for e in census["environments"] if e["environment_id"] == env["environment_id"])
        assert rec["sha256"] == entry["sha256"] and rec["source"] == "bindingdb_patents"
        base = ROOT / "bindingdb_campaigns"
        build_path = base / "reports/pool_builds" / (rec["pool_id"] + ".json")
        build = json.loads(build_path.read_text())
        source_path = base / build["input_file"]
        assert digest(source_path) == build["input_sha256"]
        source = json.loads(source_path.read_text())
        rows = {r["id"]: r for r in source["records"]}
        assert len(rows) == len(source["records"])
        import re
        strip = lambda x: re.sub(r"[A-Z]\d?$", "", x.upper())
        patent = strip(source["metadata"]["patent"])
        assert not any(h.get("exclude_from_reward_recommendation") and h.get("status", "").startswith("held_pending")
                       and strip(h["patent"]) == patent
                       and (not h.get("assay_keys") or source["metadata"]["assay_key"] in h["assay_keys"])
                       for h in holds)
        audit_path = base / "audits/chemistry/full" / (env["environment_id"] + ".validation.json")
        audit = json.loads(audit_path.read_text())
        assert audit["sha256"] == entry["sha256"]
        assert audit["validator_sha256"] == digest(base / "src/validate_environments.py")
        assert all(audit[k]["passed"] for k in ("chemistry", "measurements", "runtime"))
        excluded, retained = [], []
        for node in env["nodes"]:
            records = node["measurement"]["source_records"]
            assert records and all(rows.get(r["id"]) == r for r in records)
            assert all(r["id"].startswith("bindingdb_patents:") and r.get("date_curation") for r in records)
            assert not any(any(r.get(k) for k in QUAL) or r.get("source_adjudication_action") == "quarantine" for r in records)
            if name == "pim1" and any(pim[str(r["bindingdb_reactant_set_id"])]["action"] != "retain" for r in records):
                excluded.append(node["id"])
            else:
                retained.append(node)
        filtered = copy.deepcopy(env)
        filtered["nodes"] = retained
        allowed = {n["id"] for n in retained}
        filtered["edges"] = [e for e in env["edges"] if e["source"] in allowed and e["target"] in allowed]
        filtered["starts"] = [s for s in env["starts"] if s in allowed]
        assert filtered["starts"]
        destination = OUT / (name + ".json")
        destination.write_text(json.dumps(filtered, separators=(",", ":")) + "\n")
        evidence = [path, source_path, build_path, audit_path]
        result["environments"][name] = {"file": destination.name, "sha256": digest(destination),
            "source_environment_sha256": entry["sha256"], "nodes": len(retained),
            "exact_nodes": sum(n["measurement"].get("p_activity") is not None for n in retained),
            "edges": len(filtered["edges"]), "excluded_alias_ambiguous_nodes": excluded,
            "source_records_checked": sum(len(n["measurement"]["source_records"]) for n in retained),
            "task_context": entry["task_context"], "source_validation": entry["source_validation"],
            "evidence": {str(p.relative_to(ROOT)): digest(p) for p in evidence}}
    for relative in ("harness/menu.py", "pilot/medchem_env/runtime.py"):
        result["input_hashes"][relative] = digest(ROOT / relative)
    (OUT / "manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: {x: v[x] for x in ("nodes", "exact_nodes", "edges", "excluded_alias_ambiguous_nodes")} for k, v in result["environments"].items()}))


if __name__ == "__main__":
    main()
