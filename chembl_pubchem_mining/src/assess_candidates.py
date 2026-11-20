"""Structure-only prequalification of archived assay candidates.

No assay value magnitude is used to form graphs or propose scaffolds. Numeric
field presence is only an eligibility screen, not certification of exact rewards.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import sys
from pathlib import Path

from mine_sources import PROJECT, existing_sources, save

sys.path.insert(0, str(PROJECT / "pilot"))
from medchem_env.graph import build_graph, graph_metrics
from medchem_env.series import filter_series, infer_common_core
from rdkit import Chem, RDLogger
import networkx as nx


def positive(value):
    try:
        return math.isfinite(float(value)) and float(value) > 0
    except (ValueError, TypeError):
        return False


def compact(metrics):
    return {"nodes": metrics["nodes"], "edges": metrics["edges"],
            "largest_components": [{k: c[k] for k in ("nodes", "edges", "diameter")} for c in metrics["components"][:10]]}


def graph_candidate(root, name, records):
    graph = build_graph(records)
    save(root / "graphs" / f"{name}.json", graph)
    net = nx.Graph()
    net.add_nodes_from(n["id"] for n in graph["nodes"])
    net.add_edges_from((e["source"], e["target"]) for e in graph["edges"])
    components = sorted(nx.connected_components(net), key=lambda c: (-len(c), sorted(c)))
    attempts = []
    for index, ids in enumerate(components[:5]):
        if len(ids) < 30:
            continue
        nodes = [n for n in graph["nodes"] if n["id"] in ids]
        proposal = infer_common_core(nodes, timeout_seconds=5)
        core = Chem.MolFromSmarts(proposal["core_smarts"])
        if core is None:
            attempts.append({"component_nodes": len(ids), "error": "no common core"})
            continue
        rw = Chem.RWMol(core)
        for i in sorted(proposal["partial_ring_core_atom_indices"], reverse=True):
            rw.RemoveAtom(i)
        parts = Chem.GetMolFrags(rw.GetMol(), asMols=True, sanitizeFrags=False)
        core = max(parts, key=lambda m: m.GetNumAtoms()) if parts else None
        if core is None or core.GetNumAtoms() < 3:
            attempts.append({"component_nodes": len(ids), "error": "no suitable connected core"})
            continue
        try:
            filtered = filter_series(graph, Chem.MolToSmarts(core), node_ids=sorted(ids), timeout_seconds=15)
            save(root / "graphs" / f"{name}_fixed_core_{index}.json", filtered)
            attempts.append({"component_nodes": len(ids), "core_atoms": core.GetNumAtoms(),
                             "search_complete": proposal["search_complete"], "graph": compact(filtered["metrics"])})
        except (ValueError, RuntimeError) as exc:
            attempts.append({"component_nodes": len(ids), "error": str(exc)})
    undefined = sum(any(str(s.type) == "Atom_Tetrahedral" and str(s.specified) == "Unspecified"
                        for s in Chem.FindPotentialStereo(Chem.MolFromSmiles(n["smiles"]))) for n in graph["nodes"])
    return {"local_edit_graph": compact(graph["metrics"]), "fixed_core_attempts": attempts,
            "undefined_tetrahedral_nodes": undefined, "structure_exclusions": graph["exclusions"],
            "status": "prequalification; no source-measurement or independent environment audit"}


def assess_pubchem(root, aid):
    descr = json.loads((root / "raw" / f"pubchem_{aid}_description.json").read_text())["PC_AssayContainer"][0]["assay"]["descr"]
    rows = [r for r in csv.DictReader((root / "raw" / f"pubchem_{aid}_record.csv").open()) if r["PUBCHEM_SID"].isdigit()]
    fields = [r["name"] for r in descr["results"] if r.get("ac")]
    selected = [r for r in rows if any(positive(r.get(f)) for f in fields) and r["PUBCHEM_EXT_DATASOURCE_SMILES"]]
    # RESULT_TAG is the assay row identity, SID the tested substance; do not collapse
    # replicate substances into exact rewards before inspecting their measurements.
    records = [{"id": f"AID{aid}:ROW{r['PUBCHEM_RESULT_TAG']}:SID{r['PUBCHEM_SID']}",
                "smiles": r["PUBCHEM_EXT_DATASOURCE_SMILES"]} for r in selected]
    summary = {"aid": aid, "name": descr["name"], "depositor": descr["aid_source"],
               "raw_rows": len(rows), "numeric_primary_field_rows": len(selected),
               "primary_fields": fields, "outcomes": dict(collections.Counter(r["PUBCHEM_ACTIVITY_OUTCOME"] for r in rows)),
               "related_aids": [x["xref"]["aid"] for x in descr.get("xref", []) if "aid" in x["xref"]],
               "reference_pmids": [x["xref"]["pmid"] for x in descr.get("xref", []) if "pmid" in x["xref"]],
               "bibliography_warning": "References can be background/methods. They are not automatic same-study joins.",
               "url": f"https://pubchem.ncbi.nlm.nih.gov/bioassay/{aid}"}
    summary.update(graph_candidate(root, f"pubchem_{aid}", records))
    save(root / "assessments" / f"pubchem_{aid}.json", summary)
    return summary


def assess_chembl(root, path):
    data = json.loads(path.read_text())
    rows = data["activities"]
    records = [{"id": str(r["activity_id"]), "smiles": r["canonical_smiles"]} for r in rows]
    summary = dict(data["summary"])
    summary.update(graph_candidate(root, path.stem, records))
    dois, pmids = existing_sources()
    summary["existing_bibliography_pool_matches"] = sorted(set(dois.get((summary.get("doi") or "").lower(), []) + pmids.get(str(summary.get("pmid") or ""), [])))
    summary["novelty_warning"] = "Exact DOI/PMID check only; deposition-to-publication and structure/measurement overlap still require resolution."
    save(root / "assessments" / f"{path.stem}.json", summary)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--pubchem-assay", action="append", type=int, default=[])
    p.add_argument("--chembl-group", action="append", type=Path, default=[])
    args = p.parse_args()
    RDLogger.DisableLog("rdApp.warning")
    for aid in args.pubchem_assay:
        print(json.dumps(assess_pubchem(args.run, aid)), flush=True)
    for path in args.chembl_group:
        print(json.dumps(assess_chembl(args.run, path)), flush=True)


if __name__ == "__main__":
    main()
