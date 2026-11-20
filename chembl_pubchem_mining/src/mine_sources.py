"""Bounded, resumable source discovery; never promotes candidates to the benchmark.

Run from the project root with Python containing requests and RDKit. All downloaded
responses, URLs, times and hashes are retained. PubChem calls are serial and paced.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import sqlite3
import time
from pathlib import Path

import requests

PROJECT = Path(__file__).resolve().parents[2]
CHEMBL = "https://www.ebi.ac.uk/chembl/api/data/"
PUG = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/"
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
SAR_QUERY = ('(SAR[ANAM] OR "structure activity"[ANAM] OR '
             '"structure-activity"[ANAM]) AND confirmatory[ACMD] '
             'NOT (ChEMBL[SNME] OR BindingDB[SNME])')


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    tmp.replace(path)


class Archive:
    def __init__(self, root):
        self.root = root
        (root / "raw").mkdir(parents=True, exist_ok=True)
        self.session = requests.Session()
        self.last = 0

    def get(self, name, url, params=None, as_json=True):
        url = requests.Request("GET", url, params=params).prepare().url
        path = self.root / "raw" / name
        meta = path.with_suffix(path.suffix + ".provenance.json")
        if path.exists() and meta.exists():
            old = json.loads(meta.read_text())
            if old["url"] != url or old["sha256"] != hashlib.sha256(path.read_bytes()).hexdigest():
                raise ValueError(f"Cache URL/hash mismatch: {path}")
            return json.loads(path.read_text()) if as_json else path.read_text()
        time.sleep(max(0, .4 - (time.monotonic() - self.last)))
        self.last = time.monotonic()
        response = self.session.get(url, timeout=(10, 60))
        response.raise_for_status()
        value = response.json() if as_json else response.text
        if as_json and ("Fault" in value or "error" in value):
            raise ValueError(value)
        path.write_bytes(response.content)
        save(meta, {"url": response.url, "retrieved_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "sha256": hashlib.sha256(response.content).hexdigest(), "bytes": len(response.content)})
        return value


def discover_pubchem(archive):
    result = archive.get("pubchem_sar_search_all.json", EUTILS + "esearch.fcgi",
                         {"db": "pcassay", "term": SAR_QUERY, "retmode": "json", "retmax": 10000})
    search = result["esearchresult"]
    if search.get("warninglist") or search.get("errorlist"):
        raise ValueError(search)
    ids = search["idlist"]
    if len(ids) != int(search["count"]):
        raise ValueError("Search truncated; paginate before reporting a census")
    rows = []
    for start in range(0, len(ids), 100):
        result = archive.get(f"pubchem_sar_summaries_{start:04d}.json", EUTILS + "esummary.fcgi",
                             {"db": "pcassay", "id": ",".join(ids[start:start+100]), "retmode": "json"})["result"]
        for uid in result["uids"]:
            r = result[uid]
            rows.append({"aid": int(uid), "name": r["assayname"], "source": r["currentsourcename"],
                         "source_assay_id": r["assaysourceid"], "tested_substances": int(r["totalsidcount"] or 0),
                         "active_substances": int(r["activesidcount"] or 0), "targets": r["proteintargetlist"],
                         "method": r["activityoutcomemethod"], "url": f"https://pubchem.ncbi.nlm.nih.gov/bioassay/{uid}"})
        print(f"PubChem summaries {len(rows)}/{len(ids)}", flush=True)
    rows.sort(key=lambda x: (-x["tested_substances"], x["aid"]))
    save(archive.root / "pubchem_candidates.json", {"query": SAR_QUERY, "count": len(rows), "assays": rows,
         "limitations": ["Source exclusions remove named depositors, not all mirrored experiments.",
                         "SAR in the name is a discovery heuristic, not chemical-series qualification.",
                         "Substance counts are not unique structures or exact measurements."]})
    return rows


def discover_chembl(archive):
    rows, offset, total = [], 0, None
    while total is None or offset < total:
        result = archive.get(f"chembl_datasets_{offset:04d}.json", CHEMBL + "document.json",
                             {"doc_type": "DATASET", "limit": 1000, "offset": offset})
        rows.extend(result["documents"])
        total = result["page_meta"]["total_count"]
        if not result["documents"]:
            raise ValueError("Empty page before total_count")
        offset = len(rows)
    save(archive.root / "chembl_datasets.json", {"total": total, "documents": rows})
    return rows


def chembl_document(archive, docid, max_rows=10000):
    doc = archive.get(f"{docid}_document.json", CHEMBL + f"document/{docid}.json")
    rows, offset, total = [], 0, None
    while total is None or offset < total:
        result = archive.get(f"{docid}_activities_{offset:05d}.json", CHEMBL + "activity.json",
                             {"document_chembl_id": docid, "limit": 1000, "offset": offset})
        total = result["page_meta"]["total_count"]
        if total > max_rows:
            save(archive.root / f"{docid}_deferred.json", {"total": total, "reason": "exceeds bounded sample", "document": doc})
            return []
        rows.extend(result["activities"])
        if not result["activities"] and len(rows) < total:
            raise ValueError("Incomplete activity pagination")
        offset = len(rows)
    if len({r["activity_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicated activity IDs")
    groups = collections.defaultdict(list)
    for r in rows:
        groups[(r["assay_chembl_id"], r["standard_type"], r["standard_units"], r["target_chembl_id"])].append(r)
    summaries = []
    for (aid, endpoint, unit, target), group in groups.items():
        usable = []
        for r in group:
            try:
                v = float(r["standard_value"])
            except (TypeError, ValueError):
                continue
            if (endpoint in {"IC50", "EC50", "Ki", "Kd"} and unit in {"nM", "uM", "M", "pM", "mM"}
                    and math.isfinite(v) and v > 0 and r["standard_relation"] in {"=", "<", ">", "<=", ">="}
                    and not r.get("data_validity_comment") and not r.get("potential_duplicate") and r.get("canonical_smiles")):
                usable.append(r)
        summary = {"document": docid, "title": doc["title"], "doi": doc.get("doi"), "pmid": doc.get("pubmed_id"),
                   "assay": aid, "target": target, "target_name": group[0].get("target_pref_name"),
                   "organism": group[0].get("target_organism"), "endpoint": endpoint, "unit": unit,
                   "rows": len(group), "usable_rows": len(usable), "unique_molecules": len({r["molecule_chembl_id"] for r in usable}),
                   "exact_molecules": len({r["molecule_chembl_id"] for r in usable if r["standard_relation"] == "="}),
                   "relations": dict(collections.Counter(r["standard_relation"] for r in usable))}
        summaries.append(summary)
        if len({r["molecule_chembl_id"] for r in usable}) >= 30:
            assay = archive.get(f"{aid}_assay.json", CHEMBL + f"assay/{aid}.json")
            save(archive.root / "chembl_groups" / f"{docid}_{aid}_{endpoint}.json",
                 {"summary": summary, "document": doc, "assay": assay, "activities": usable,
                  "status": "candidate; source and structure audit required"})
    save(archive.root / f"{docid}_groups.json", summaries)
    return summaries


def pubchem_assay(archive, aid):
    description = archive.get(f"pubchem_{aid}_description.json", PUG + f"assay/aid/{aid}/description/JSON")
    archive.get(f"pubchem_{aid}_record.csv", PUG + f"assay/aid/{aid}/CSV", as_json=False)
    archive.get(f"pubchem_{aid}_concise.csv", PUG + f"assay/aid/{aid}/concise/CSV", as_json=False)
    return description


def existing_sources():
    """Exact bibliography overlap flags; absence is not proof of novelty."""
    con = sqlite3.connect(f"file:{PROJECT}/bindingdb_campaigns/data/curated.sqlite?mode=ro", uri=True)
    dois, pmids = collections.defaultdict(list), collections.defaultdict(list)
    for pid, raw in con.execute("select id,metadata from pools"):
        meta = json.loads(raw)
        if meta.get("article_doi"):
            dois[meta["article_doi"].strip().lower().removeprefix("https://doi.org/")].append(pid)
        if meta.get("pmid"):
            pmids[str(meta["pmid"]).strip()].append(pid)
    con.close()
    return dois, pmids


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--discover", choices=["pubchem", "chembl"])
    p.add_argument("--chembl-document", action="append", default=[])
    p.add_argument("--pubchem-assay", type=int, action="append", default=[])
    args = p.parse_args()
    archive = Archive(args.run)
    if args.discover == "pubchem":
        discover_pubchem(archive)
    elif args.discover == "chembl":
        discover_chembl(archive)
    for doc in args.chembl_document:
        print(json.dumps(chembl_document(archive, doc)), flush=True)
    for aid in args.pubchem_assay:
        pubchem_assay(archive, aid)
        print(f"Archived PubChem AID {aid}", flush=True)


if __name__ == "__main__":
    main()
