#!/usr/bin/env python3
"""Reproducible, non-destructive target metadata audit for the 621 candidates.

No model calls or ligand queries. UniProt records establish identifier meanings;
curated assay decisions live separately from immutable source metadata.
"""
import argparse
import concurrent.futures
import datetime as dt
import hashlib
import json
import pathlib
import time
import urllib.error
import urllib.request
import urllib.parse

ROOT = pathlib.Path(__file__).resolve().parent / "target-memory-20261112"
SOURCE = ROOT / "private/target-contexts.json"
AUDIT = ROOT / "identity-audit"
CACHE = AUDIT / "uniprot"
# Candidates are resolved against official records before any correction is used.
EXTRA_ACCESSIONS = [
    "Q99640", "P23975", "Q96RQ9", "P17706", "Q93009", "P22681",
    "Q13191", "P49137", "P15391", "Q8NAC1", "P04234", "Q8N6C8",
    "P06730", "P10721", "Q00534", "Q07912", "P06746", "P22694",
    "P05121", "P29350", "Q15116", "P10909", "P35638", "P23921", "P31350",
    "P37231", "P25774",
]


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def fetch_one(accession):
    path = CACHE / f"{accession}.json"
    if path.exists():
        return json.loads(path.read_text())
    url = f"https://rest.uniprot.org/uniprotkb/{accession}.json"
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=45) as response:
                raw = response.read()
                record = json.loads(raw)
                seq = record.get("sequence", {}).get("value", "")
                result = {
                    "requested_accession": accession,
                    "source_url": url,
                    "retrieved_at": dt.datetime.now(dt.timezone.utc).isoformat(),
                    "response_sha256": hashlib.sha256(raw).hexdigest(),
                    "resolved_url": response.url,
                    "primaryAccession": record.get("primaryAccession"),
                    "secondaryAccessions": record.get("secondaryAccessions", []),
                    "uniProtkbId": record.get("uniProtkbId"),
                    "entryType": record.get("entryType"),
                    "entryAudit": record.get("entryAudit"),
                    "inactiveReason": record.get("inactiveReason"),
                    "proteinDescription": record.get("proteinDescription", {}),
                    "genes": record.get("genes", []),
                    "organism": record.get("organism", {}),
                    "sequence_length": len(seq) if seq else None,
                    "sequence_sha256": hashlib.sha256(seq.encode()).hexdigest() if seq else None,
                }
                write_json(path, result)
                return result
        except (urllib.error.URLError, TimeoutError) as exc:
            if attempt == 2:
                return {"requested_accession": accession, "error": str(exc), "source_url": url}
            time.sleep(attempt + 1)


def fetch():
    source = json.loads(SOURCE.read_text())
    accessions = sorted({a for t in source for e in t["environments"] for a in (e["uniprot"] or [])} | set(EXTRA_ACCESSIONS))
    CACHE.mkdir(parents=True, exist_ok=True)
    # Field-limited batches avoid downloading irrelevant full annotations.
    missing = [a for a in accessions if not (CACHE / f"{a}.json").exists()]
    for offset in range(0, len(missing), 40):
        batch = missing[offset:offset + 40]
        url = "https://rest.uniprot.org/uniprotkb/accessions?" + urllib.parse.urlencode({
            "accessions": ",".join(batch), "format": "json",
            "fields": "accession,id,protein_name,gene_names,organism_name,organism_id",
        })
        raw = urllib.request.urlopen(url, timeout=60).read()
        response = json.loads(raw)
        for r in response.get("results", []):
            acc = r["primaryAccession"]
            if acc not in batch:
                continue  # Redirects are resolved individually below.
            r.update(requested_accession=acc, source_url=url,
                     record_url=f"https://www.uniprot.org/uniprotkb/{acc}/entry",
                     retrieved_at=dt.datetime.now(dt.timezone.utc).isoformat(),
                     response_sha256=hashlib.sha256(raw).hexdigest())
            write_json(CACHE / f"{acc}.json", r)
        print(f"Fetched batch {offset // 40 + 1}", flush=True)
    missing = [a for a in accessions if not (CACHE / f"{a}.json").exists()]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        unresolved = list(executor.map(fetch_one, missing))
    records = [json.loads((CACHE / f"{a}.json").read_text()) for a in accessions if (CACHE / f"{a}.json").exists()]
    records += [r for r in unresolved if "error" in r]
    write_json(AUDIT / "uniprot-fetch-manifest.json", {
        "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "requested": len(accessions),
        "success": sum("error" not in r for r in records),
        "errors": [r for r in records if "error" in r],
    })
    print(json.dumps({"requested": len(accessions), "errors": [r for r in records if "error" in r]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["fetch"])
    args = parser.parse_args()
    fetch()
