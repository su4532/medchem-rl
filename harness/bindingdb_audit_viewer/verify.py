"""Validate audit joins and display semantics without changing scientific data.

Run: pilot/.venv/bin/python harness/bindingdb_audit_viewer/verify.py
The viewer must already be running on port 8774 (or --url).
"""
import argparse
import hashlib
import importlib.util
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("audit_viewer", ROOT / "harness/bindingdb_audit_viewer.py")
viewer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(viewer)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8774")
    args = parser.parse_args()
    checks = []

    def check(name, passed):
        assert passed, name
        checks.append(name)

    def get(path, **params):
        with urlopen(args.url + path + ("?" + urlencode(params) if params else ""), timeout=60) as response:
            return json.load(response)

    store = viewer.Store()
    index = get("/api/index")
    check("All 100 frozen environments available and hashes verified", len(index["environments"]) == len(store.index) == 100)
    check("All 92,290 original patent records indexed", sum(store.raw_meta["counts"].values()) == 92290)

    # Every saved source identifier must resolve within its own patent. This
    # catches accidental joins by monomer alone across endpoints or patents.
    missing = []
    source_rows = source_links = 0
    for patent in sorted(store.patents):
        raw = store.raw(patent)
        for (p, rsid), mappings in store.refs.items():
            if p != patent:
                continue
            source_rows += 1
            source_links += len(mappings)
            if rsid not in raw:
                missing.append([patent, rsid])
            for mapping in mappings:
                check_id = viewer.source_rsid(mapping["record"])
                assert check_id == rsid
    check("Every graph source row resolves in the same patent", not missing)

    # An earlier, independent extraction of the entire WDR5 patent is the
    # regression oracle, including all aliases, targets, units and relations.
    fixture = json.loads((ROOT / "output/hts-starts-20261114/wdr5-bindingdb-raw-records.json").read_text())
    raw = store.raw("US11319299")
    check("WDR5 includes all 785 original rows", len(raw) == len(fixture["records"]) == 785)
    for original in fixture["records"]:
        record = raw[original["BindingDB Reactant_set_id"]]
        assert record["raw_fields"] == {k: original[k] for k in fixture["header"][:40]}
        assert record["smiles"] == original["Ligand SMILES"]
        assert record["name"] == original["BindingDB Ligand Name"]
        assert record["target"] == original["Target Name"]
    checks.append("Every WDR5 raw field agrees with independent archive extraction")

    env = next(e for e in store.index if e["patent"] == "US11319299")
    params = dict(patent=env["patent"], environment=env["id"])
    detail = get("/api/record", **params, record="1166720")
    m = detail["mappings"][0]
    check("Compound 8 exact row joins its saved graph node", detail["raw"]["compound"] == "BDBM552953" and m["node_id"] == "mol_9988180d8ad69ddbb31d")
    check("Compound 8 source 0.300 nM is retained", detail["raw"]["activities"] == [{"endpoint": "Kd (nM)", "text": "0.300", "unit": "nM"}] and m["record"]["value"] == .3 and m["value_equal"] is True)
    check("Graph aggregation stays separate from original row", len(m["measurement"]["source_records"]) == 2 and math.isclose(10 ** (9 - m["measurement"]["p_activity"]), math.sqrt(.3 * .323)))
    compound55 = get("/api/record", **params, record="1166767")
    check("Compound 55 displays Kd >200 nM, reversing its pActivity upper bound", compound55["mappings"][0]["display_activities"] == [{"endpoint": "Kd (nM)", "text": ">200", "unit": "nM"}])
    for bound, strict, expected in [("upper", True, ">10"), ("upper", False, ">=10"), ("lower", True, "<10"), ("lower", False, "<=10")]:
        converted = viewer.graph_activities({"endpoint": "Kd (nM)", "original_unit": "nM", "p_activity_" + bound: 8, "p_activity_" + bound + "_strict": strict})
        check("Concentration bound conversion " + expected, converted[0]["text"] == expected)
    check("All three patent aliases retained without inventing a stored alias", len(detail["raw"]["patent_aliases"]) == 3 and not m["stored_aliases"])
    compound = get("/api/records", **params, q="BDBM552953")
    check("One compound retains five distinct assay source rows", compound["total"] == 5)
    enzyme = get("/api/record", **params, record="1167443")
    check("43 nM enzyme row is curated but never falsely joined to Kd node", not enzyme["mappings"] and enzyme["curated"] and enzyme["raw"]["activities"][0]["text"] == "43.0" and enzyme["curated"][0]["record"]["endpoint"] == "IC50 (nM)")
    other = get("/api/record", **params, record="370504")
    check("Other target label remains separate", not other["mappings"] and other["raw"]["target"] == "Histone-lysine N-methyltransferase 2A")
    rows = get("/api/records", **params, flag="mapped")
    check("322 WDR5 nodes correctly expose their 325 source measurements", rows["total"] == 325 and env["nodes"] == 322)
    row_search = get("/api/records", **params, q=str(detail["raw"]["source_row"]))
    check("Physical archive row is searchable", any(r["rsid"] == "1166720" for r in row_search["rows"]))

    corrected = next(e for e in store.index if e["patent"] == "US11066414")
    changed = get("/api/records", patent=corrected["patent"], environment=corrected["id"], flag="target_changed")
    check("Corrected target remains visibly different from source label", changed["total"] > 0)
    correction = get("/api/record", patent=corrected["patent"], environment=corrected["id"], record=changed["rows"][0]["rsid"])
    check("EGFR source and MAP3K8 adjudication both retained", correction["raw"]["target"] != correction["mappings"][0]["target"] and correction["mappings"][0]["overlay"]["status"] == "target_mismatch")

    check("Stereoisomers do not receive a false structure match", viewer.structure_equal("N[C@@H](C)C(=O)O", "N[C@H](C)C(=O)O") is False)
    check("Charges and isotope labels are preserved", viewer.structure_equal("[13CH4]", "C") is False and viewer.structure_equal("[NH4+]", "N") is False)
    activity = {"activities": [{"endpoint": "Kd (nM)", "unit": "nM", "text": "<0.5"}]}
    extracted = dict(endpoint="Kd (nM)", unit="nM", value=.5, relation="<=")
    check("Strict bounds are not silently equated", viewer.value_equal(activity, extracted) is False)
    check("Different units are not silently equated", viewer.value_equal(activity, {**extracted, "relation": "<", "unit": "uM"}) is False)

    for side in ["raw", "ours"]:
        with urlopen(args.url + "/api/structure?" + urlencode({**params, "record": "1166720", "side": side})) as response:
            check(side + " molecular depiction renders SVG", response.status == 200 and b"<svg" in response.read())
    with urlopen(args.url + "/patent/US11319299?q=Example+8", timeout=60) as response:
        source = viewer.BeautifulSoup(response.read(), "html.parser")
        check("Patent retains original drawings and searchable text", len(source.select("article img")) > 100 and "Example 8" in source.get_text())
        check("Patent source scripts removed", not source.select("article script,article iframe,article object") and not source.select("article [onclick],article [onload]"))
        check("Patent reader prevents third-party script execution", "script-src 'self'" in response.headers["Content-Security-Policy"])
    for path in ["/AGENTS.md", "/../AGENTS.md", "/patent/../../AGENTS.md", "/api/record?patent=missing&record=1"]:
        try:
            urlopen(args.url + path).read()
            raise AssertionError("Unexpectedly exposed " + path)
        except HTTPError as error:
            check("Rejects invalid or non-public route " + path, error.code in [400, 404])

    for entry in store.entries.values():
        assert hashlib.sha256(Path(entry["path"]).read_bytes()).hexdigest() == entry["sha256"]
    checks.append("Frozen environment hashes remain unchanged after validation")
    report = dict(passed=True, timestamp=datetime.now(timezone.utc).isoformat(), checks=checks,
                  environments=len(store.index), original_records=92290, graph_source_rows=source_rows,
                  graph_source_links=source_links, wdr5_counts=rows["counts"],
                  limitation="Checks viewer data fidelity and joins, not independent identity verification against patent drawings.")
    destination = viewer.OUT / "validation.json"
    destination.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
