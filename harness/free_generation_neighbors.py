"""Private nearest-neighbor and hypothetical graph-extension analysis.

Only the queried off-pool node is added to the stored measured graph. Other
generated molecules never serve as intermediates. No output is fed to a model.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import time

import networkx as nx
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator, rdFMCS, rdMolDescriptors
from rdkit.Chem.Draw import rdMolDraw2D

from benchmark import digest, save
from free_generation import molecule_keys
from medchem_env.graph import _fragmentations, build_graph, canonical_structure
from medchem_env.series import filter_series

METHOD = "morgan-r2-2048-chiral-fixed-scaffold-extension-v1"


def identity(text):
    return hashlib.sha256(text.encode()).hexdigest()[:24]


class Neighbors:
    def __init__(self, row):
        self.row = row
        self.data = json.loads(Path(row["path"]).read_text())
        self.nodes = sorted(self.data["nodes"], key=lambda n: n["smiles"])
        self.by_id = {n["id"]: n for n in self.nodes}
        self.mols = [Chem.MolFromSmiles(n["smiles"]) for n in self.nodes]
        self.generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)
        self.fps = [self.generator.GetFingerprint(m) for m in self.mols]
        self.by_smiles = {n["smiles"]: n["id"] for n in self.nodes}
        self.rules = self.data["metadata"]["graph_rules"]
        self.core = self.data["metadata"]["series_audit"]["core_smarts"]
        self.graph = nx.Graph()
        self.graph.add_nodes_from(self.by_id)
        self.graph.add_edges_from((e["source"], e["target"]) for e in self.data["edges"])
        self.fragment_index = None

    def index_fragments(self):
        if self.fragment_index is not None: return
        self.fragment_index = defaultdict(set)
        for node, mol in zip(self.nodes, self.mols):
            if node.get("edit_exclusion_reason"): continue
            for part in _fragmentations(mol, self.rules["max_variable_heavy_atoms"], Fraction(self.rules["min_core_fraction"]), Counter()):
                self.fragment_index[part["shared_core"]].add(node["id"])

    def connections(self, smiles, mol):
        self.index_fragments()
        candidates = set()
        for part in _fragmentations(mol, self.rules["max_variable_heavy_atoms"], Fraction(self.rules["min_core_fraction"]), Counter()):
            candidates.update(self.fragment_index.get(part["shared_core"], ()))
        if self.rules["single_tetrahedral_stereocenter_flips"]:
            for atom in mol.GetAtoms():
                if atom.GetChiralTag() in {Chem.ChiralType.CHI_TETRAHEDRAL_CW, Chem.ChiralType.CHI_TETRAHEDRAL_CCW}:
                    mutant = Chem.Mol(mol); mutant.GetAtomWithIdx(atom.GetIdx()).InvertChirality()
                    hit = self.by_smiles.get(canonical_structure(mutant))
                    if hit: candidates.add(hit)
        if not candidates: return [], 0
        local = build_graph([dict(id="proposal", smiles=smiles)] +
            [dict(id=n, smiles=self.by_id[n]["smiles"]) for n in sorted(candidates)],
            max_variable_heavy_atoms=self.rules["max_variable_heavy_atoms"],
            min_core_fraction=float(Fraction(self.rules["min_core_fraction"])),
            include_stereo_flips=self.rules["single_tetrahedral_stereocenter_flips"], compute_metrics=False)
        query_id = local["source_id_to_node"].get("proposal")
        connections = []
        for edge in local["edges"]:
            if query_id not in (edge["source"], edge["target"]): continue
            # Re-run the same fixed-scaffold qualification, with deterministic
            # pairwise R-group alignment. Preserve the original measured graph.
            checked = filter_series(local, self.core, node_ids=[edge["source"], edge["target"]],
                                    compute_metrics=False, timeout_seconds=5)
            if checked["edges"]:
                retained = checked["edges"][0]
                other = retained["target"] if retained["source"] == query_id else retained["source"]
                connections.append(dict(node_id=other, edit=retained["edit"], series_edit=retained["series_edit"]))
        return sorted(connections, key=lambda c: self.by_id[c["node_id"]]["smiles"]), len(candidates)

    def analyze(self, smiles):
        canonical, _, _ = molecule_keys(smiles)
        mol = Chem.MolFromSmiles(canonical)
        scores = DataStructs.BulkTanimotoSimilarity(self.generator.GetFingerprint(mol), self.fps)
        order = sorted(range(len(scores)), key=lambda i: (-scores[i], self.nodes[i]["smiles"]))
        best = order[0]; closest = self.nodes[best]; other = self.mols[best]
        mcs = rdFMCS.FindMCS([mol, other], timeout=2, ringMatchesRingOnly=True, completeRingsOnly=True,
            matchValences=True, bondCompare=rdFMCS.BondCompare.CompareOrderExact,
            atomCompare=rdFMCS.AtomCompare.CompareElements)
        query = Chem.MolFromSmarts(mcs.smartsString) if mcs.smartsString else None
        a = list(mol.GetSubstructMatch(query)) if query else []
        b = list(other.GetSubstructMatch(query)) if query else []
        if canonical in self.by_smiles:
            connections = []; candidate_count = 0
            path = [self.by_smiles[canonical]]; distance = 0
        else:
            connections, candidate_count = self.connections(canonical, mol)
            distances = nx.single_source_shortest_path_length(self.graph, closest["id"])
            reachable = [c for c in connections if c["node_id"] in distances]
            if reachable:
                entry = min(reachable, key=lambda c: (distances[c["node_id"]], self.by_id[c["node_id"]]["smiles"]))
                path = ["proposal"] + nx.shortest_path(self.graph, entry["node_id"], closest["id"])
                distance = len(path)-1
            else:
                path = []; distance = None
        return dict(method=METHOD, canonical_smiles=canonical, closest_id=closest["id"], closest_smiles=closest["smiles"],
            similarity=scores[best], tanimoto_distance=1-scores[best],
            top_neighbors=[dict(id=self.nodes[i]["id"], smiles=self.nodes[i]["smiles"], similarity=scores[i]) for i in order[:5]],
            nearest_ties=sum(abs(s-scores[best]) < 1e-12 for s in scores),
            proposal_heavy_atoms=mol.GetNumHeavyAtoms(), closest_heavy_atoms=other.GetNumHeavyAtoms(),
            proposal_formula=rdMolDescriptors.CalcMolFormula(mol), closest_formula=rdMolDescriptors.CalcMolFormula(other),
            proposal_formal_charge=Chem.GetFormalCharge(mol), closest_formal_charge=Chem.GetFormalCharge(other),
            common_atoms=mcs.numAtoms, common_bonds=mcs.numBonds, mcs_search_complete=not mcs.canceled,
            proposal_atoms_outside_common=mol.GetNumHeavyAtoms()-len(a), closest_atoms_outside_common=other.GetNumHeavyAtoms()-len(b),
            proposal_highlight_atoms=[i for i in range(mol.GetNumAtoms()) if i not in a],
            closest_highlight_atoms=[i for i in range(other.GetNumAtoms()) if i not in b],
            common_smarts=mcs.smartsString,
            direct_edge_to_closest=any(c["node_id"] == closest["id"] for c in connections),
            hypothetical_graph_hops=distance, graph_connection_count=len(connections), local_edit_candidate_count=candidate_count,
            hypothetical_path=[dict(id=n, smiles=canonical if n == "proposal" else self.by_id[n]["smiles"]) for n in path],
            connections=connections,
            graph_distance_scope="Existing measured graph plus this proposal only; validated new edges use stored local edit rules and fixed scaffold, with pairwise R-group alignment. Unconnected means no verified attachment under this implementation, not a chemical impossibility or infinite minimum edit distance.",
            atom_difference_scope="Atoms outside a ring-complete element/bond MCS; not a minimum graph-edit distance. Stereo/charge differences can remain even with zero highlighted atoms.")


def depict(smiles, path, highlight=()):
    mol = Chem.MolFromSmiles(smiles)
    drawer = rdMolDraw2D.MolDraw2DCairo(640, 360)
    options = drawer.drawOptions(); options.clearBackground = True
    options.bondLineWidth = 1.5; options.minFontSize = 12; options.maxFontSize = 22
    options.setHighlightColour((1.0, .76, .38, .65))
    rdMolDraw2D.PrepareAndDrawMolecule(drawer, mol, highlightAtoms=list(highlight))
    drawer.FinishDrawing(); path.write_bytes(drawer.GetDrawingText())


def export(root, viewer):
    cfg = json.loads((root / "experiment.json").read_text())
    dist = viewer / "dist"; dist.mkdir(parents=True, exist_ok=True)
    images = dist / "molecules"; images.mkdir(exist_ok=True)
    rows, checked = [], 0
    environment_by_id = {r["environment_id"]: r for r in cfg["environments"]}
    for path in sorted((root / "runs").glob("*/*/*/*.transition.json")):
        record = json.loads(path.read_text())
        eid = record["environment"]; canonical = record.get("canonical_smiles")
        record["id"] = f"{record['arm']}/{eid}/{record['seed']}/{record['step']}/{record['attempt']}"
        row = environment_by_id[eid]; record["pool_size"] = row["nodes"]
        record["nearest"] = None
        if canonical:
            key = identity(eid + ":" + canonical)
            cache = root / "neighbors" / eid / (identity(canonical) + ".json")
            if cache.exists():
                record["nearest"] = json.loads(cache.read_text()); checked += 1
                record["nearest"].pop("connections", None)
            qname = key + "-proposal.png"
            if not (images / qname).exists():
                depict(canonical, images / qname, (record["nearest"] or {}).get("proposal_highlight_atoms", []))
            # A plain image may predate the analysis; give highlighted images a distinct name.
            if record["nearest"]:
                qname = key + "-highlight.png"
                if not (images / qname).exists(): depict(canonical, images / qname, record["nearest"]["proposal_highlight_atoms"])
                nname = key + "-nearest.png"
                if not (images / nname).exists(): depict(record["nearest"]["closest_smiles"], images / nname, record["nearest"]["closest_highlight_atoms"])
                record["nearest_image"] = "molecules/" + nname
                for node in record["nearest"]["hypothetical_path"]:
                    name = identity(node["smiles"]) + ".png"
                    if not (images / name).exists(): depict(node["smiles"], images / name)
                    node["image"] = "molecules/" + name
            record["proposal_image"] = "molecules/" + qname
        rows.append(record)
    result = json.loads((root / "results.json").read_text()) if (root / "results.json").exists() else None
    complete = json.loads((root / "completion.json").read_text()) if (root / "completion.json").exists() else None
    payload = dict(title="Free-form molecule generation", protocol=cfg["protocol"], updated_at_unix=time.time(),
        environments=[{k: r[k] for k in ["environment_id", "target", "nodes", "source_unique_molecules"]} for r in cfg["environments"]],
        rows=rows, results=result, completion=complete, analyzed=checked,
        methods=dict(similarity="Morgan radius 2, 2048 bits, chirality enabled; closest in this environment, ties broken by canonical SMILES.",
            identity=cfg["matching"], graph="Hypothetically add only this proposal to the existing measured graph, then find a shortest path to its nearest fingerprint match. New edges pass the original local edit and fixed-scaffold rules (pairwise R-group alignment). A disconnected result is not an absolute chemical edit distance.",
            highlights="Orange atoms fall outside the shared ring-complete MCS. Highlight counts are not graph hops; stereochemical differences may have no highlighted atoms.",
            isolation="Nearest molecules, similarity, graph paths and hidden labels are analyst-only and were not returned to either model."))
    # JSON fetch for the local server, JS data for an offline file-opening fallback.
    save(dist / "data.json", payload)
    (dist / "data.js").write_text("window.EXPERIMENT_DATA=" + json.dumps(payload, ensure_ascii=False).replace("</", "<\\/") + ";\n")
    return payload


def analyze(root, viewer, watch=False):
    cfg = json.loads((root / "experiment.json").read_text())
    models = {}
    provenance = dict(method=METHOD, source_sha256=digest(__file__),
        graph_sha256=digest(Path(__file__).parents[1] / "pilot/medchem_env/graph.py"),
        series_sha256=digest(Path(__file__).parents[1] / "pilot/medchem_env/series.py"))
    destination = root / "neighbor-analysis.json"
    if destination.exists() and json.loads(destination.read_text()) != provenance:
        raise ValueError("Neighbor-analysis code changed; retain a separate version")
    save(destination, provenance)
    rows = {r["environment_id"]: r for r in cfg["environments"]}
    while True:
        new = 0
        for path in sorted((root / "runs").glob("*/*/*/*.transition.json")):
            record = json.loads(path.read_text())
            if not record["valid"]: continue
            eid, smiles = record["environment"], record["canonical_smiles"]
            cache_dir = root / "neighbors" / eid; cache_dir.mkdir(parents=True, exist_ok=True)
            cache = cache_dir / (identity(smiles) + ".json")
            if cache.exists(): continue
            if eid not in models: models[eid] = Neighbors(rows[eid])
            value = models[eid].analyze(smiles)
            value["provenance"] = provenance
            save(cache, value); new += 1
            if new % 10 == 0: print(json.dumps({"new_analyses": new, "environment": eid}), flush=True)
        payload = export(root, viewer)
        print(json.dumps({"proposals": len(payload["rows"]), "analyzed": payload["analyzed"], "new": new}), flush=True)
        done = payload["completion"] is not None
        if not watch or done:
            # Recheck after the snapshot: inference may have finished during analysis.
            valid = sum(r["valid"] for r in payload["rows"])
            if not watch or valid == payload["analyzed"]: break
        time.sleep(10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--viewer", type=Path, required=True)
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args(); RDLogger.DisableLog("rdApp.warning")
    analyze(args.root.resolve(), args.viewer.resolve(), args.watch)
