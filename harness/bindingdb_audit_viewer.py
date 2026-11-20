"""Read-only BindingDB → extracted record → benchmark molecule audit viewer.

Run with pilot/.venv/bin/python harness/bindingdb_audit_viewer.py --port 8774.
Only its own output cache is written. No source, graph, or experiment is edited.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import html
import json
import math
import re
import sqlite3
import threading
import zipfile
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urlparse

from bs4 import BeautifulSoup
from rdkit import Chem, RDLogger
from rdkit.Chem.Draw import rdMolDraw2D

ROOT = Path(__file__).resolve().parent.parent
STATIC = ROOT / "harness/bindingdb_audit_viewer"
OUT = ROOT / "output/bindingdb-audit-viewer-20261114"
MANIFEST = ROOT / "harness/memory-benchmark-20261112/manifest.private.json"
ARCHIVE = ROOT / "bindingdb_campaigns/data/curated_raw/BindingDB_Patents_202610_tsv.zip"
DB = ROOT / "bindingdb_campaigns/data/curated.sqlite"
PATENTS = ROOT / "harness/patent-target-probes-20261112/sources"
LOCK = threading.RLock()
ENDPOINTS = {"Ki (nM)": "nM", "IC50 (nM)": "nM", "Kd (nM)": "nM", "EC50 (nM)": "nM", "kon (M-1-s-1)": "M⁻¹ s⁻¹", "koff (s-1)": "s⁻¹"}
RDLogger.DisableLog("rdApp.warning")


def read(path):
    return json.loads(path.read_bytes())


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def aliases_for(name, patent):
    """Preserve every patent-qualified alias; never guess a unique example."""
    return [{"raw": a.strip(), "label": re.sub(r"^" + re.escape(patent) + r"\s*,\s*", "", a.strip())}
            for a in name.split("::") if re.match(r"^\s*" + re.escape(patent) + r"\s*,", a)]


@lru_cache(maxsize=100000)
def canonical(smiles):
    try:
        mol = Chem.MolFromSmiles(smiles)
        return Chem.MolToSmiles(mol, isomericSmiles=True) if mol else None
    except Exception:
        return None


def structure_equal(a, b):
    x, y = canonical(a), canonical(b)
    return None if not x or not y else x == y


def numeric_cell(text):
    match = re.fullmatch(r"\s*([<>]=?|=|~)?\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*", str(text))
    return (match.group(1) or "=", float(match.group(2))) if match else None


def value_equal(raw, record):
    cells = {a["endpoint"]: a for a in raw["activities"]}
    cell = cells.get(record.get("endpoint"))
    if not cell or record.get("value") is None:
        return None
    parsed = numeric_cell(cell["text"])
    if not parsed:
        return None
    if record.get("unit") != cell["unit"]:
        return False
    return parsed[0] == record.get("relation", "=") and math.isclose(parsed[1], record["value"], rel_tol=1e-9, abs_tol=1e-12)


def source_rsid(record):
    value = record.get("bindingdb_reactant_set_id")
    if value:
        return str(value)
    match = re.match(r"bindingdb_patents:(\d+):", record.get("source_original_record_id", record.get("id", "")))
    return match.group(1) if match else None


def graph_activities(measurement):
    """Convert graph pActivity back to concentration, reversing bound direction."""
    unit = measurement.get("original_unit") or "nM"
    exponent = {"M": 0, "mM": 3, "uM": 6, "µM": 6, "nM": 9, "pM": 12}.get(unit)
    if exponent is None:
        return []
    def cell(p, relation="", original=None):
        value = original if original is not None else 10 ** (exponent - p)
        return dict(endpoint=measurement.get("endpoint", ""), text=relation + format(value, ".6g"), unit=unit)
    if measurement.get("p_activity") is not None:
        return [cell(measurement["p_activity"], original=measurement.get("original_value"))]
    result = []
    for bound, relation in [("upper", ">"), ("lower", "<")]:
        p = measurement.get("p_activity_" + bound)
        if p is not None:
            strict = measurement.get("p_activity_" + bound + "_strict", False)
            result.append(cell(p, relation + ("" if strict else "=")))
    return result


class Store:
    def __init__(self):
        raw = MANIFEST.read_bytes()
        self.manifest_sha = sha(raw)
        self.entries = json.loads(raw)["environments"]
        self.environments, self.index, self.refs = {}, [], {}
        for ordinal, (eid, entry) in enumerate(self.entries.items(), 1):
            path = Path(entry["path"])
            content = path.read_bytes()
            if sha(content) != entry["sha256"]:
                raise ValueError("Frozen environment hash mismatch: " + eid)
            env = json.loads(content)
            meta = env["metadata"]
            overlay = entry.get("target_overlay", {})
            patent = overlay.get("patent") or meta["source_metadata"]["patent"]
            target = overlay.get("adjudicated_target") or meta["target"]
            nodes = {n["id"]: n for n in env["nodes"]}
            self.environments[eid] = dict(nodes=nodes, metadata=meta, overlay=overlay, target=target, path=str(path), sha256=entry["sha256"])
            self.index.append(dict(id=eid, ordinal=ordinal, patent=patent, target=target, source_target=meta["target"], endpoint=meta["endpoint"], nodes=len(nodes)))
            for node in nodes.values():
                for record in node["measurement"].get("source_records", []):
                    rsid = source_rsid(record)
                    if rsid:
                        self.refs.setdefault((patent, rsid), []).append(dict(environment=eid, node=node["id"], record=record))
        self.patents = {e["patent"] for e in self.index}
        OUT.mkdir(parents=True, exist_ok=True)
        with (OUT / "prepare.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            self.prepare_raw_cache()
        self.raw_meta = read(OUT / "data/index.json")
        for item in self.index:
            item["raw_records"] = self.raw_meta["counts"].get(item["patent"], 0)

    def prepare_raw_cache(self):
        directory = OUT / "data"
        directory.mkdir(parents=True, exist_ok=True)
        stat = ARCHIVE.stat()
        identity = dict(schema=1, archive=str(ARCHIVE), size=stat.st_size, mtime_ns=stat.st_mtime_ns, manifest_sha256=self.manifest_sha)
        receipt = directory / "index.json"
        if receipt.exists():
            old = read(receipt)
            if old.get("identity") == identity and all((directory / (p + ".json")).exists() for p in self.patents):
                return
        print("Indexing the original BindingDB TSV for the 100 benchmark patents…", flush=True)
        collected = {p: [] for p in self.patents}
        with zipfile.ZipFile(ARCHIVE) as archive:
            member = next(n for n in archive.namelist() if n.endswith(".tsv"))
            with archive.open(member) as stream:
                header = next(stream).decode("utf-8-sig").rstrip("\r\n").split("\t")
                for source_row, line in enumerate(stream, 2):
                    cells = line.decode("utf-8").rstrip("\r\n").split("\t")
                    if len(cells) < 40 or cells[21] not in self.patents:
                        continue
                    row = dict(zip(header, cells))
                    patent, name = cells[21], cells[5]
                    activities = [dict(endpoint=k, text=row[k].strip(), unit=u) for k, u in ENDPOINTS.items() if row.get(k, "").strip()]
                    collected[patent].append(dict(rsid=cells[0], monomer_id=cells[4], compound="BDBM" + cells[4], smiles=cells[1], inchikey=cells[3], name=name,
                        aliases=name.split("::"), patent_aliases=aliases_for(name, patent), target=cells[6], organism=cells[7], activities=activities,
                        patent=patent, source_row=source_row, raw_fields={k: row.get(k, "") for k in header[:40]},
                        links=dict(compound=cells[26], target=cells[27], pair=cells[28], patent="https://patents.google.com/patent/" + patent + "/en")))
        counts = {}
        for patent, rows in collected.items():
            counts[patent] = len(rows)
            path = directory / (patent + ".json")
            temp = path.with_suffix(".tmp")
            temp.write_text(json.dumps(rows, separators=(",", ":")))
            temp.replace(path)
        temp = receipt.with_suffix(".tmp")
        temp.write_text(json.dumps(dict(identity=identity, archive_sha256=sha(ARCHIVE.read_bytes()), member=member, counts=counts), indent=2))
        temp.replace(receipt)
        print(f"Indexed {sum(counts.values()):,} original records.", flush=True)

    @lru_cache(maxsize=8)
    def raw(self, patent):
        if patent not in self.patents:
            raise ValueError("Unknown benchmark patent")
        rows = read(OUT / "data" / (patent + ".json"))
        result = {r["rsid"]: r for r in rows}
        if len(rows) != len(result):
            raise ValueError("Duplicate BindingDB source-row IDs require explicit adjudication")
        return result

    @lru_cache(maxsize=8)
    def curated(self, patent):
        result = {}
        with sqlite3.connect("file:" + str(DB) + "?mode=ro", uri=True) as db:
            pools = db.execute("SELECT id,metadata FROM pools WHERE json_extract(metadata,'$.patent')=?", (patent,)).fetchall()
            for pid, text in pools:
                meta = json.loads(text)
                for payload, in db.execute("SELECT payload FROM measurements WHERE pool=?", (pid,)):
                    record = json.loads(payload)
                    rsid = source_rsid(record)
                    if rsid:
                        result.setdefault(rsid, []).append(dict(pool_id=pid, target=meta.get("target"), assay=meta.get("assay"), assay_key=meta.get("assay_key"), assay_description=meta.get("assay_description"), record=record))
        return result

    def matches(self, patent, rsid, eid):
        return [m for m in self.refs.get((patent, rsid), []) if not eid or m["environment"] == eid]

    @lru_cache(maxsize=12)
    def summaries(self, patent, eid):
        curated = self.curated(patent)
        summaries = []
        for raw in self.raw(patent).values():
            matches = self.matches(patent, raw["rsid"], eid)
            flags = set()
            for m in matches:
                env = self.environments[m["environment"]]
                node = env["nodes"][m["node"]]
                if structure_equal(raw["smiles"], node["smiles"]) is False:
                    flags.add("structure_changed")
                if value_equal(raw, m["record"]) is False:
                    flags.add("value_changed")
                if raw["target"].casefold() != env["target"].casefold():
                    flags.add("target_changed")
            if not matches:
                flags.add("outside_graph")
            if raw["rsid"] not in curated:
                flags.add("not_curated")
            if len(raw["patent_aliases"]) > 1:
                flags.add("multiple_aliases")
            summary = {k: raw[k] for k in ["rsid", "compound", "monomer_id", "patent_aliases", "activities", "target", "source_row"]}
            summary.update(flags=sorted(flags), mapped=len(matches), curated=raw["rsid"] in curated,
                search=" ".join([raw["rsid"], str(raw["source_row"]), raw["compound"], raw["name"], raw["target"], *[a["endpoint"] + " " + a["text"] for a in raw["activities"]]]).casefold())
            summaries.append(summary)
        return summaries

    def records(self, patent, eid, query="", flag="", offset=0, limit=60):
        all_rows = self.summaries(patent, eid)
        rows = [r for r in all_rows if (not query or query.casefold() in r["search"]) and
                (not flag or (flag == "mapped" and r["mapped"]) or flag in r["flags"])]
        counts = {f: sum((bool(r["mapped"]) if f == "mapped" else f in r["flags"]) for r in all_rows)
                  for f in ["mapped", "structure_changed", "value_changed", "target_changed", "outside_graph", "not_curated", "multiple_aliases"]}
        return dict(total=len(rows), patent_total=len(all_rows), counts=counts, offset=offset,
                    rows=[{k: v for k, v in r.items() if k != "search"} for r in rows[offset:offset + limit]])

    @lru_cache(maxsize=2048)
    def detail(self, patent, rsid, eid):
        raw = self.raw(patent)[rsid]
        mappings = []
        for m in self.matches(patent, rsid, eid):
            env = self.environments[m["environment"]]
            node, record = env["nodes"][m["node"]], m["record"]
            saved_alias = {k: record[k] for k in ["source_patent_alias", "source_alias", "source_aliases"] if record.get(k)}
            mappings.append(dict(environment=m["environment"], node_id=node["id"], smiles=node["smiles"], target=env["target"], source_target=env["metadata"]["target"],
                assay=env["metadata"].get("assay"), assay_description=env["metadata"].get("assay_description"), overlay=env["overlay"],
                stored_aliases=saved_alias, record=record, measurement=node["measurement"], display_activities=graph_activities(node["measurement"]),
                structure_equal=structure_equal(raw["smiles"], node["smiles"]), source_structure_equal=structure_equal(raw["smiles"], record["smiles"]), value_equal=value_equal(raw, record),
                path=env["path"], sha256=env["sha256"], identity_flags=node.get("identity_flags", [])))
        return dict(raw=raw, mappings=mappings, curated=self.curated(patent).get(rsid, []),
                    provenance=dict(archive=str(ARCHIVE), archive_sha256=self.raw_meta["archive_sha256"], member=self.raw_meta["member"], source_row=raw["source_row"], manifest=str(MANIFEST), manifest_sha256=self.manifest_sha),
                    alias_note="Parsed patent aliases are derived by this viewer from BindingDB Ligand Name. They are not saved pipeline aliases or independent patent-identity verification.")

    @lru_cache(maxsize=1024)
    def draw(self, patent, rsid, eid, side, mapping_index=0):
        d = self.detail(patent, rsid, eid)
        if side == "raw":
            smiles = d["raw"]["smiles"]
        elif d["mappings"]:
            smiles = d["mappings"][mapping_index]["smiles"]
        elif d["curated"]:
            smiles = d["curated"][mapping_index]["record"]["smiles"]
        else:
            raise ValueError("No associated extracted structure")
        text = canonical(smiles)
        if not text:
            raise ValueError("Structure could not be parsed; inspect the raw SMILES")
        with LOCK:
            mol = Chem.MolFromSmiles(text)
            drawer = rdMolDraw2D.MolDraw2DSVG(700, 380)
            opts = drawer.drawOptions()
            opts.padding = .07
            opts.addStereoAnnotation = True
            rdMolDraw2D.PrepareAndDrawMolecule(drawer, mol)
            drawer.FinishDrawing()
            return drawer.GetDrawingText()

    @lru_cache(maxsize=5)
    def patent_html(self, patent):
        if patent not in self.patents:
            raise ValueError("Unknown patent")
        source = PATENTS / (patent + ".html")
        soup = BeautifulSoup(source.read_text(), "html.parser")
        section = soup.select_one('section[itemprop="description"]')
        if section is None:
            raise ValueError("Cached patent description unavailable")
        for tag in list(section.find_all(["script", "style", "iframe", "object", "embed", "form", "base", "link"])):
            tag.decompose()
        for tag in section.find_all(True):
            for attr in list(tag.attrs):
                if attr.lower().startswith("on") or attr.lower() in ["srcdoc", "style"]:
                    del tag[attr]
            if tag.name == "img":
                src = tag.get("src", "")
                if not src.startswith("https://patentimages.storage.googleapis.com/"):
                    tag.decompose()
                    continue
                tag["loading"] = "lazy"
            if tag.name == "a":
                href = tag.get("href", "")
                if not (href.startswith("https://") or href.startswith("http://") or href.startswith("#")):
                    tag.attrs.pop("href", None)
                tag["target"], tag["rel"] = "_blank", "noopener noreferrer"
        receipt = read(source.with_suffix(".json")) if source.with_suffix(".json").exists() else {}
        title = html.escape(receipt.get("title", patent))
        return f'''<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{patent} · cached patent</title><link rel="stylesheet" href="/patent.css"></head><body>
<header><div><strong>{patent}</strong><span>Original patent description · cached source</span></div><a href="https://patents.google.com/patent/{patent}/en" target="_blank" rel="noopener">Open original ↗</a>
<form id="search"><input id="query" aria-label="Search patent" placeholder="Example 8, Table 2, assay…"><button>Find</button><button type="button" id="prev">↑</button><button type="button" id="next">↓</button><output id="count"></output></form></header>
<main><h1>{title}</h1><p class="note">Cached HTML is displayed without executable source content. Chemical images load from the patent publisher. Search is navigation, not an automatic compound-to-drawing verification.</p><article id="source">{section}</article></main><script src="/patent.js"></script></body></html>'''


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        try:
            url = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            if url.path == "/api/index":
                value = dict(environments=STORE.index, snapshot=ARCHIVE.name, manifest_sha256=STORE.manifest_sha, default_patent="US11319299")
            elif url.path == "/api/records":
                value = STORE.records(q["patent"], q.get("environment", ""), q.get("q", ""), q.get("flag", ""), max(0, int(q.get("offset", 0))), 60)
            elif url.path in ["/api/record", "/api/export"]:
                value = STORE.detail(q["patent"], q["record"], q.get("environment", ""))
            elif url.path == "/api/structure":
                svg = STORE.draw(q["patent"], q["record"], q.get("environment", ""), q.get("side", "raw"), int(q.get("mapping", 0)))
                self.send(200, svg.encode(), "image/svg+xml")
                return
            elif url.path.startswith("/patent/"):
                self.send(200, STORE.patent_html(url.path.removeprefix("/patent/")).encode(), "text/html")
                return
            else:
                filename = {"/": "index.html", "/app.js": "app.js", "/style.css": "style.css", "/patent.js": "patent.js", "/patent.css": "patent.css"}.get(url.path)
                if not filename:
                    self.send(404, b"Not found", "text/plain")
                    return
                mime = {"html": "text/html", "js": "text/javascript", "css": "text/css"}[filename.rsplit(".", 1)[-1]]
                self.send(200, (STATIC / filename).read_bytes(), mime)
                return
            self.send(200, json.dumps(value, ensure_ascii=False, allow_nan=False).encode(), "application/json")
        except (KeyError, ValueError, IndexError, FileNotFoundError) as exc:
            self.send(400, json.dumps({"error": str(exc)}).encode(), "application/json")
        except Exception as exc:
            self.log_error("%s", repr(exc))
            self.send(500, json.dumps({"error": str(exc)}).encode(), "application/json")

    def send(self, status, body, mime):
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "private, max-age=3600" if mime == "image/svg+xml" else "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' data: https://patentimages.storage.googleapis.com; style-src 'self' 'unsafe-inline'; script-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'self'")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        if len(args) > 1 and str(args[1]) == "200":
            return
        super().log_message(format, *args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8774)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    STORE = Store()
    print(f"Verified {len(STORE.index)} frozen environments. BindingDB audit: http://127.0.0.1:{args.port}", flush=True)
    if not args.prepare_only:
        ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()
