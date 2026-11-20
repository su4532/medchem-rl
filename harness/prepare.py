"""Freeze a six-environment pilot manifest without modifying graphs/catalogs."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from menu import ROOT, MeasuredPool, VERSION, CONTEXT_SCHEMA
from context import generate, reviewed_for, GENERATOR_VERSION

sys.path.insert(0, str(ROOT / "bindingdb_campaigns/src"))
from audit_evidence import resolve_audit

SELECTED = {
    "pim1": "bindingdb_patents_76e30a0d876475b9__36f2f7414d45",
    "cdk9": "bindingdb_patents_f440e5ee1bcfec62__18286183fbde",
    "p2x3": "bindingdb_patents_fb6c779faeae575e__66ef2c54bec5",
    "syk": "GSK_SYK_0e7f3499856a__09fc5dd586c9",
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(output, panel="pilot"):
    root = ROOT / "bindingdb_campaigns"
    catpath = root / "reports/environment_catalog.json"
    catalog = json.loads(catpath.read_text())
    pins = {}

    def pin(path, expected=None):
        path = Path(path).resolve()
        digest = sha(path)
        if expected is not None and digest != expected:
            raise ValueError("Stale evidence: " + str(path))
        if str(path) in pins and pins[str(path)] != digest:
            raise ValueError("Evidence changed during preparation")
        pins[str(path)] = digest
        return digest

    pin(catpath)
    for key, relative in [
        ("validator_sha256", "src/validate_environments.py"),
        ("provenance_sha256", "reports/provenance_groups.json"),
        ("source_review_overrides_sha256", "reports/catalog_source_review_overrides.json"),
    ]:
        pin(root / relative, catalog[key])
    for item in catalog["source_validation_evidence"]:
        pin(root / item["file"], item["sha256"])
    entries = {}
    selected = SELECTED if panel == "pilot" else {
        next((name for name, eid in SELECTED.items() if eid == row["environment_id"]), row["environment_id"]): row["environment_id"]
        for row in catalog["environments"] if row.get("potential_sequential_training")
        and not row.get("source_review_required") and not row.get("source_review_holds")}
    for name, eid in selected.items():
        row = next(r for r in catalog["environments"] if r["environment_id"] == eid)
        if not row["potential_sequential_training"] or row.get("source_review_required") or row.get("source_review_holds"):
            raise ValueError("Selected environment has an admission hold: " + eid)
        for relative, expected in [
            (row["environment_file"], row["environment_sha256"]),
            (row["pool_file"], row["pool_sha256"]),
            (row["audit_file"], row["audit_sha256"]),
            ("reports/pool_builds/" + row["pool_id"] + ".json", row["build_report_sha256"]),
        ]:
            pin(root / relative, expected)
        resolution = resolve_audit(root, environment_file=row["environment_file"], pool_file=row["pool_file"],
                                   report_file="reports/pool_builds/" + row["pool_id"] + ".json",
                                   audit_file=row["audit_file"], version=catalog["builder_version"])
        differences = sorted(k for k in set(resolution) | set(row["audit_resolution"])
                             if resolution.get(k) != row["audit_resolution"].get(k))
        # This panel has canonical audits. Permit only the previously diagnosed
        # resolver source-hash refresh; never blanket-waive changed source evidence.
        if any(k != "resolver_sha256" for k in differences):
            raise ValueError("Unexpected catalog difference: " + eid + ": " + str(differences))
        for item in resolution["evidence"]:
            pin(root / item["file"], item["sha256"])
        pin(root / "src/audit_evidence.py", resolution["resolver_sha256"])
        entries[name] = {"path": str((root / row["environment_file"]).resolve()),
                         "sha256": row["environment_sha256"], "nodes": row["nodes"],
                         "exact_nodes": row["exact_nodes"], "audit_resolution": resolution,
                         "source_validation": row["source_validation"],
                         "catalog_fields_refreshed_in_this_manifest_only": differences}
    auditpath = ROOT / "pilot/results/independent-audit.json"
    audit = json.loads(auditpath.read_text())
    pin(auditpath)
    if audit["verdict"] != "QUALIFIED_PASS" or audit["blocking_issues"]:
        raise ValueError("Pilot source audit is not admitted")
    for name in ("jak1", "moonshot"):
        path = ROOT / "pilot/environments" / (name + ".json")
        pool = MeasuredPool.load(path)
        check = audit["environment_checks"][name]
        if pool.fingerprint != check["canonical_environment_sha256"]:
            raise ValueError("Pilot environment changed after independent audit")
        pin(path, audit["files_sha256"]["environments/" + name + ".json"])
        entries[name] = {"path": str(path), "sha256": sha(path), "nodes": len(pool.nodes),
                         "exact_nodes": check["exact_measurements"],
                         "source_validation": check,
                         "qualification": "Existing qualified source-mapping audit; no new experimental or drawing audit."}
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    context_path = output.with_name(output.stem + ".contexts.json")
    contexts = {}
    for name, entry in entries.items():
        metadata = json.loads(Path(entry["path"]).read_text())["metadata"]
        contexts[name] = generate(metadata, reviewed_for(entry["sha256"]))
        entry["task_context"] = contexts[name]["public"]
        entry["context_generation"] = contexts[name]["generation"]
        for evidence in contexts[name]["evidence"]:
            if "local_file" in evidence:
                pin(ROOT / evidence["local_file"], evidence["sha256"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with context_path.open("x") as f:
        json.dump(contexts, f, ensure_ascii=False, indent=2); f.write("\n")
    pin(context_path)
    for name in ("menu.py", "prepare.py", "run.py", "context.py",
                 "task_contexts.private.json", "reviewed_context_bindings.private.json"):
        pin(ROOT / "harness" / name)
    for path, digest in pins.items():
        if sha(path) != digest:
            raise ValueError("Evidence changed before manifest write")
    manifest = {"protocol": VERSION, "context_schema": CONTEXT_SCHEMA,
                "context_generator": GENERATOR_VERSION, "panel": panel,
                "task_contexts_path": str(context_path), "environments": entries, "pins": pins,
                "scope": "Selected existing environments only. Original catalog, source records, graphs, and audits unchanged.",
                "limitations": ["Historical candidate-availability bias persists.",
                                "No new full original-drawing audit or private-campaign validation.",
                                "Other environments in the main catalog are not promoted by this manifest."]}
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--panel", choices=["pilot", "screened"], default="pilot")
    args = parser.parse_args()
    result = prepare(args.output, args.panel)
    print(json.dumps({"manifest": str(args.output.resolve()), "environments": list(result["environments"])}))
