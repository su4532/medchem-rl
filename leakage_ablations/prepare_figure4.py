"""Build the shared five-view Figure 4 evaluation from verified archive files."""

import argparse
import gzip
import json
from pathlib import Path
from statistics import median

from leakage_ablations.assay_recall import finite_number, sha256
from leakage_ablations.assay_requests import FIGURE4_SCHEMA, FIGURE4_VIEWS, SYSTEM, sample_digest
from leakage_ablations.assay_run import validated_jobs, write_json


SEED = 20261205
SOURCES = {
    "PIM kinase — isoform unspecified": (
        "validation_5DIA-5E6_94f9e29a1085__aff407f810a8",
        "Serine/threonine-protein kinase PIM", "Ki", None,
    ),
    "KIT V654A": (
        "bindingdb_patents_657cffc0df78d160__c4349843ad19",
        "Mast/stem cell growth factor receptor Kit [V654A]", "IC50 (nM)", "",
    ),
    "PARP1": (
        "bindingdb_patents_4ba51e6480b29267__fc5e0317e3ad",
        "Poly [ADP-ribose] polymerase 1", "Ki (nM)", "Homo sapiens",
    ),
    "Human TLR9": (
        "bindingdb_patents_11d71f8bd0ce340e__82d6c767705e",
        "Toll-like receptor 9", "IC50 (nM)", "Homo sapiens",
    ),
    "Cathepsin S C25S": (
        "GC4_CatS_f2046a8fb04a__693632996641",
        "Cathepsin S C25S", "IC50", None,
    ),
}


def exact(measurement):
    return measurement.get("relation", "=") == "=" and finite_number(measurement.get("p_activity"))


def prepare(panel, sources):
    manifest_bytes = (panel / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    rows = {row["environment_id"]: row for row in manifest["environments"]}
    if (len(rows), manifest["views"], manifest["budget_percent"]) != (139, 139, 10):
        raise ValueError("Expected the frozen 139-view panel")

    records, requests, provenance = {}, {}, {}
    for label, (view_id, target, endpoint, organism) in SOURCES.items():
        row = rows[view_id]
        blob = (sources / f"{view_id}.source.private.json").read_bytes()
        if sha256(blob) != row["source_sha256"]:
            raise ValueError(f"Source digest differs for {label}")
        source = json.loads(blob)
        meta = source["metadata"]
        if (meta["target"], meta["endpoint"], meta.get("organism")) != (target, endpoint, organism):
            raise ValueError(f"Source metadata differs for {label}")
        pool = [node for node in source["nodes"] if exact(node["measurement"])]
        if len(pool) != row["exact_count"] or len(pool) < 10:
            raise ValueError(f"Exact-outcome roster differs for {label}")
        selected = sorted(pool, key=lambda node: sha256(
            json.dumps([SEED, view_id, node["id"]]).encode("utf-8")))[:10]
        for node in selected:
            sample_id = f"q{len(records) + 1:05d}"
            records[sample_id] = {
                "view_id": view_id, "provenance_group": row["provenance_group"],
                "node_id": node["id"], "measurement": {
                    "relation": "=", "p_activity": node["measurement"]["p_activity"],
                },
            }
            content = {"target": label, "endpoint": FIGURE4_VIEWS[label], "smiles": node["smiles"]}
            requests[sample_id] = [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": json.dumps(content, sort_keys=True, ensure_ascii=False)},
            ]
        provenance[view_id] = {"target": label, "source_sha256": row["source_sha256"]}

    excluded_groups = {row["provenance_group"] for row in records.values()}
    baseline_values = []
    fit_views = 0
    for row in rows.values():
        if row["provenance_group"] in excluded_groups:
            continue
        blob = (panel / row["file"]).read_bytes()
        if sha256(blob) != row["sha256"]:
            raise ValueError("Baseline panel digest differs")
        values = [node["measurement"]["p_activity"] for node in json.loads(gzip.decompress(blob))["nodes"]
                  if exact(node["measurement"])]
        baseline_values.extend(values)
        fit_views += bool(values)
    sample = {
        "schema": "figure4-paper-five-sample-v1", "panel_sha256": sha256(manifest_bytes),
        "seed": SEED, "views": provenance, "records": records,
        "pooled_baseline": {"p_activity": median(baseline_values), "fit_views": fit_views,
                            "fit_exact_records": len(baseline_values)},
    }
    bundle = {"schema": FIGURE4_SCHEMA, "sample_sha256": sample_digest(sample), "requests": requests}
    validated_jobs(bundle, 50)
    return sample, bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("panel", "sources", "output"):
        parser.add_argument(f"--{argument}", required=True, type=Path)
    args = parser.parse_args()
    sample, bundle = prepare(args.panel, args.sources)
    args.output.mkdir(parents=True)
    write_json(args.output / "sample.private.json", sample)
    write_json(args.output / "requests.json", bundle)


if __name__ == "__main__":
    main()
