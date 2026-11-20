"""Create reviewable pool inputs outside the frozen corpus; never promote them.

Only explicitly mapped PubChem columns are supported. Activity scores, curve-fit
Potency fields with extrapolation caveats, and categorical inactives are not
silently converted into exact potency rewards.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from pathlib import Path

from mine_sources import save

PUBCHEM_COLUMNS = {
    1056: ("IC50_Mean", "IC50_Mean_Qualifier", "TNAP"),
    743408: ("IC50_EBI2 (antagonists)_Mean", "IC50_EBI2 (antagonists)_Mean_Qualifier", "EBI2 / GPR183"),
    652212: ("IC50", None, "TASK1 / KCNK3"),
    652211: ("IC50", None, "TASK3 / KCNK9"),
}
EXPONENT = {"M": 0, "mM": 3, "uM": 6, "nM": 9, "pM": 12}


def measurement(value, relation, unit):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value) or value <= 0 or relation not in {"=", ">", "<", ">=", "<="} or unit not in EXPONENT:
        return None
    return {"value": value, "relation": relation, "unit": unit, "exact": relation == "=",
            "p_activity": EXPONENT[unit] - math.log10(value) if relation == "=" else None}


def pubchem_pool(root, aid):
    column, qualifier, target = PUBCHEM_COLUMNS[aid]
    path = root / "raw" / f"pubchem_{aid}_record.csv"
    descr = json.loads((root / "raw" / f"pubchem_{aid}_description.json").read_text())["PC_AssayContainer"][0]["assay"]["descr"]
    field = next(r for r in descr["results"] if r["name"] == column)
    table = list(csv.DictReader(path.open()))
    unit_row = next(r for r in table if r["PUBCHEM_RESULT_TAG"] == "RESULT_UNIT")
    if field.get("unit") != 5 or unit_row[column].upper() != "MICROMOLAR":
        raise ValueError("Expected explicitly verified micromolar column")
    records, excluded = [], []
    for row in table:
        if not row["PUBCHEM_SID"].isdigit():
            continue
        relation = row[qualifier].strip() if qualifier else "="
        measured = measurement(row[column], relation, "uM")
        rid = f"AID{aid}:ROW{row['PUBCHEM_RESULT_TAG']}:SID{row['PUBCHEM_SID']}"
        if measured is None or not row["PUBCHEM_EXT_DATASOURCE_SMILES"]:
            excluded.append({"id": rid, "reason": "missing_or_unsupported_quantitative_result_or_structure", "raw_record": row})
            continue
        records.append({"id": rid, "source_compound_id": "SID" + row["PUBCHEM_SID"],
                        "smiles": row["PUBCHEM_EXT_DATASOURCE_SMILES"], "endpoint": "IC50", **measured,
                        "source_url": f"https://pubchem.ncbi.nlm.nih.gov/bioassay/{aid}",
                        "source_file": str(path.resolve()), "source_result_tag": row["PUBCHEM_RESULT_TAG"],
                        "source_column": column, "source_qualifier_column": qualifier,
                        "relation_evidence": "explicit qualifier column" if qualifier else "reported numerical IC50; blank results excluded; no bound inferred from categorical outcome",
                        "pubchem_sid": row["PUBCHEM_SID"], "pubchem_cid": row["PUBCHEM_CID"], "raw_record": row})
    pool = {"pool_id": f"pubchem_aid_{aid}_ic50", "source": "pubchem_direct_deposition",
            "metadata": {"document": f"PubChem:AID{aid}", "assay": f"AID{aid}", "assay_key": f"AID{aid}",
                         "assay_description": descr["name"], "target": target, "endpoint": "IC50", "unit": "uM",
                         "depositor": descr["aid_source"], "protocol": descr.get("protocol"),
                         "related_aids": [x for x in descr.get("xref", []) if "aid" in x["xref"]],
                         "qualification": "staged_candidate_pending_source_identity_measurement_and_independent_environment_audit",
                         "chronology": "unknown; source deposition date is not assay-result availability",
                         "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}, "records": records}
    save(root / "staged_pools" / f"{pool['pool_id']}.json", pool)
    save(root / "dispositions" / f"{pool['pool_id']}.json", {"retained_rows": len(records), "excluded": excluded})
    return {"pool": pool["pool_id"], "rows": len(records), "bounds": sum(not r["exact"] for r in records), "excluded": len(excluded)}


def chembl_pool(root, path):
    data = json.loads(path.read_text())
    s = data["summary"]
    doc, assay = data["document"], data["assay"]
    parent_ids = re.findall(r"(?:publication\s+|Supplementary Data to\s+)(CHEMBL\d+)", doc["title"], flags=re.IGNORECASE)
    link_path = root / "chembl_publication_links.json"
    links = json.loads(link_path.read_text()) if link_path.exists() else []
    publication = next((link for link in links if link["dataset"] == s["document"]), None)
    records = []
    for row in data["activities"]:
        measured = measurement(row["standard_value"], row["standard_relation"], row["standard_units"])
        if measured is None:
            raise ValueError("Previously screened ChEMBL row no longer qualifies")
        records.append({"id": f"CHEMBL_ACTIVITY:{row['activity_id']}", "source_compound_id": row["molecule_chembl_id"],
                        "smiles": row["canonical_smiles"], "endpoint": row["standard_type"], **measured,
                        "source_url": f"https://www.ebi.ac.uk/chembl/explore/assay/{s['assay']}",
                        "source_file": str(path.resolve()), "raw_record": row})
    pool = {"pool_id": path.stem.lower(), "source": "chembl_source_linked",
            "metadata": {"document": s["document"], "article_doi": doc.get("doi"), "pmid": doc.get("pubmed_id"),
                         "title": doc["title"], "assay": s["assay"], "assay_key": s["assay"],
                         "explicit_parent_document_ids": parent_ids, "publication_link": publication,
                         "provenance_split_group": "doi:" + publication["doi"] if publication and publication.get("doi") else parent_ids[0] if len(parent_ids) == 1 else s["document"],
                         "assay_description": assay.get("description"), "target": s["target_name"], "organism": s["organism"],
                         "endpoint": s["endpoint"], "unit": s["unit"], "chembl_assay_metadata": assay,
                         "qualification": "staged_candidate_pending_source_identity_measurement_and_independent_environment_audit",
                         "chronology": "unknown; publication dates are not assay-result availability"}, "records": records}
    save(root / "staged_pools" / f"{pool['pool_id']}.json", pool)
    return {"pool": pool["pool_id"], "rows": len(records), "bounds": sum(not r["exact"] for r in records)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    args = p.parse_args()
    results = [pubchem_pool(args.run, aid) for aid in PUBCHEM_COLUMNS]
    results += [chembl_pool(args.run, path) for path in sorted((args.run / "chembl_groups").glob("*.json"))]
    save(args.run / "staged_pool_summary.json", results)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
