"""Fixed-scaffold/R-group coherence audit layered over the local edit graph.

A local matched-pair graph can chain across chemistry or hide two scaffold-site
changes inside one removed branch. This module aligns a single explicit scaffold
across the proposed series, reconstructs every R-group decomposition, and keeps
only substitution edges changing one R-group column. The chosen scaffold still
needs a chemical/source audit; an MCS is a proposal, not evidence of a campaign.
"""

from __future__ import annotations

import copy
from collections import Counter

from rdkit import Chem
from rdkit.Chem import rdFMCS, rdRGroupDecomposition

from .graph import canonical_structure, graph_metrics


def infer_common_core(nodes: list[dict], *, timeout_seconds: int = 20) -> dict:
    """Propose an exact-element, exact-bond MCS with complete-ring matching enabled.

    No activity information is read. A timeout returns a valid common subgraph
    but makes no maximality claim; callers must inspect ``search_complete``.
    Chirality is audited subsequently by exact reconstruction and edit witnesses.
    RDKit's complete-ring option can still leave isolated atoms from substituent
    rings at a core boundary. These are explicitly flagged for chemical review.
    """
    mols = [Chem.MolFromSmiles(node["smiles"]) for node in nodes]
    if not mols or any(m is None for m in mols):
        raise ValueError("nodes must contain at least one valid molecule")
    result = rdFMCS.FindMCS(
        mols, timeout=timeout_seconds, threshold=1.0, ringMatchesRingOnly=True,
        completeRingsOnly=True, matchValences=True,
        atomCompare=rdFMCS.AtomCompare.CompareElements,
        bondCompare=rdFMCS.BondCompare.CompareOrderExact,
    )
    query = Chem.MolFromSmarts(result.smartsString)
    partial_ring_atoms = []
    if query is not None:
        match = mols[0].GetSubstructMatch(query)
        partial_ring_atoms = [i for i, source_index in enumerate(match)
                              if mols[0].GetAtomWithIdx(source_index).IsInRing()
                              and not query.GetAtomWithIdx(i).IsInRing()]
    return {
        "core_smarts": result.smartsString, "core_atoms": result.numAtoms,
        "core_bonds": result.numBonds, "search_complete": not result.canceled,
        "nodes_examined": len(nodes),
        "nodes_with_match": sum(m.HasSubstructMatch(query) for m in mols) if query is not None else 0,
        "partial_ring_core_atom_indices": partial_ring_atoms,
        "partial_ring_warning": "Review/remove isolated atoms from substituent rings before using this as an R-group scaffold."
                                if partial_ring_atoms else None,
        "interpretation": "Structure-only common-scaffold proposal; inspect chemical meaning and source series before acceptance.",
    }


def _parse_fragment(smiles: str) -> Chem.Mol:
    params = Chem.SmilesParserParams()
    params.removeHs = False
    params.parseName = False
    mol = Chem.MolFromSmiles(smiles, params)
    if mol is None:
        raise ValueError("invalid serialized R-group fragment")
    return mol


def reconstruct_rgroups(row: dict[str, str]) -> str:
    """Join atom-map-labeled R groups onto their core and return exact CXSMILES."""
    parts = [_parse_fragment(row[label]) for label in sorted(row)]
    combined = parts[0]
    for part in parts[1:]:
        combined = Chem.CombineMols(combined, part)
    product = Chem.molzip(combined)
    Chem.SanitizeMol(product)
    params = Chem.RemoveHsParameters()
    params.showWarnings = False
    product = Chem.RemoveHs(product, params)
    Chem.AssignStereochemistry(product, cleanIt=True, force=True)
    return canonical_structure(product)


def _stereo_free(fragment: str) -> str:
    mol = _parse_fragment(fragment)
    Chem.RemoveStereochemistry(mol)
    return canonical_structure(mol)


def filter_series(graph: dict, core_smarts: str, *, node_ids: list[str] | None = None,
                  compute_metrics: bool = True, timeout_seconds: float = 60,
                  series_name: str | None = None) -> dict:
    """Return a filtered graph plus source-auditable fixed-core decomposition.

    ``node_ids`` restricts to a proposed component or source-defined series. The
    input graph is never mutated. A retained substitution edge must have one
    changed R label, an identical labeled scaffold, and a local edit witness whose
    unchanged core still contains the entire fixed scaffold. R groups with two
    scaffold attachments are conservatively excluded. Single stereocenter flips
    remain distinct edit types and must preserve every constitutional R-group
    column. Symmetry alignment is deterministic for the sorted input order but
    remains an algorithmic convention rather than source-provided R numbering.
    """
    core = Chem.MolFromSmarts(core_smarts)
    if core is None or core.GetNumAtoms() == 0:
        raise ValueError("core_smarts must define a nonempty scaffold without attachment dummies")
    if any(a.GetAtomicNum() == 0 for a in core.GetAtoms()):
        raise ValueError("fixed scaffold must specify elements and contain no attachment dummies")
    wanted = set(node_ids) if node_ids is not None else {n["id"] for n in graph["nodes"]}
    nodes = sorted((n for n in graph["nodes"] if n["id"] in wanted), key=lambda n: n["id"])
    mols = [Chem.MolFromSmiles(n["smiles"]) for n in nodes]
    if any(m is None for m in mols):
        raise ValueError("graph contains invalid normalized molecule")
    params = rdRGroupDecomposition.RGroupDecompositionParameters()
    params.removeAllHydrogenRGroups = False
    params.removeAllHydrogenRGroupsAndLabels = False
    params.allowMultipleRGroupsOnUnlabelled = True
    params.allowNonTerminalRGroups = False
    params.doTautomers = False
    params.doEnumeration = False
    params.matchingStrategy = rdRGroupDecomposition.RGroupMatching.GreedyChunks
    params.substructMatchParams.useChirality = True
    params.timeout = timeout_seconds
    if nodes:
        raw_rows, unmatched = rdRGroupDecomposition.RGroupDecompose(
            [core], mols, asSmiles=False, asRows=True, options=params)
    else:
        raw_rows, unmatched = [], []
    unmatched = set(unmatched)
    matched_nodes = [node for i, node in enumerate(nodes) if i not in unmatched]
    if len(matched_nodes) != len(raw_rows):
        raise RuntimeError("R-group decomposition returned incomplete results; reduce pool or increase timeout")
    exclusions = [{"node_id": nodes[i]["id"], "reason": "fixed_scaffold_not_matched"} for i in sorted(unmatched)]
    rows, core_variants = {}, Counter()
    for node, raw in zip(matched_nodes, raw_rows):
        row = {label: canonical_structure(mol) for label, mol in raw.items()}
        invalid = None
        for label, mol in raw.items():
            if label == "Core":
                continue
            if len(Chem.GetMolFrags(mol)) != 1 or sum(a.GetAtomicNum() == 0 for a in mol.GetAtoms()) != 1:
                invalid = "R_group_is_disconnected_or_has_multiple_scaffold_attachments"
                break
        if invalid is None:
            try:
                if reconstruct_rgroups(row) != node["smiles"]:
                    invalid = "R_group_exact_reconstruction_failed"
            except (ValueError, RuntimeError):
                invalid = "R_group_reconstruction_error"
        if invalid:
            exclusions.append({"node_id": node["id"], "reason": invalid})
            continue
        rows[node["id"]] = row
        core_variants[row["Core"]] += 1

    edge_rejections, retained, witness_cache = Counter(), [], {}
    candidate_edges = [e for e in graph["edges"] if e["source"] in wanted and e["target"] in wanted]
    for edge in candidate_edges:
        source, target = rows.get(edge["source"]), rows.get(edge["target"])
        if source is None or target is None:
            edge_rejections["endpoint_not_validly_decomposed"] += 1
            continue
        edit = edge["edit"]
        labels = sorted((set(source) | set(target)) - {"Core"})
        changed = [label for label in labels if source.get(label) != target.get(label)]
        if edit["kind"] == "single_tetrahedral_stereocenter_flip":
            if any(label not in source or label not in target or
                   _stereo_free(source[label]) != _stereo_free(target[label])
                   for label in ["Core", *labels]):
                edge_rejections["stereoflip_R_group_constitution_or_alignment_changed"] += 1
                continue
            out = copy.deepcopy(edge)
            out["series_edit"] = {"kind": "single_tetrahedral_stereocenter_flip", "changed_R_labels": changed}
            retained.append(out)
            continue
        if source["Core"] != target["Core"]:
            edge_rejections["labeled_scaffold_changed"] += 1
            continue
        if len(changed) != 1:
            edge_rejections[f"changed_R_group_columns_{len(changed)}"] += 1
            continue
        witnesses = []
        for witness in edit["witnesses"]:
            shared = witness["shared_core"]
            if shared not in witness_cache:
                mol = _parse_fragment(shared)
                witness_cache[shared] = mol.HasSubstructMatch(core, useChirality=True)
            if witness_cache[shared]:
                witnesses.append(witness)
        if not witnesses:
            edge_rejections["no_edit_witness_preserves_entire_fixed_scaffold"] += 1
            continue
        out = copy.deepcopy(edge)
        out["edit"]["witnesses"] = copy.deepcopy(witnesses)
        out["series_edit"] = {
            "kind": "one_fixed_scaffold_R_group_changed", "changed_R_label": changed[0],
            "source_R_group": source[changed[0]], "target_R_group": target[changed[0]],
            "other_R_groups_identical": True,
        }
        retained.append(out)
    result = {k: copy.deepcopy(v) for k, v in graph.items() if k not in {"nodes", "edges", "metrics"}}
    result["nodes"] = [copy.deepcopy(n) for n in nodes if n["id"] in rows]
    result["edges"] = retained
    result["input_map"] = [r for r in result.get("input_map", []) if r["node_id"] in rows]
    result["source_id_to_node"] = {k: v for k, v in result.get("source_id_to_node", {}).items() if v in rows}
    result["source_id_conflicts"] = {k: [n for n in v if n in rows]
                                    for k, v in result.get("source_id_conflicts", {}).items() if any(n in rows for n in v)}
    result["series_audit"] = {
        "series_name": series_name, "core_smarts": core_smarts, "core_atoms": core.GetNumAtoms(),
        "candidate_nodes": len(nodes), "retained_nodes": len(rows),
        "candidate_edges": len(candidate_edges), "retained_edges": len(retained),
        "node_exclusions": exclusions, "edge_rejection_counts": dict(edge_rejections),
        "R_group_rows": rows, "labeled_core_variants": dict(core_variants),
        "reconstruction_verified_nodes": len(rows),
        "variable_R_labels": sorted({label for row in rows.values() for label in row if label != "Core"}),
        "alignment": "RDKit fixed-core R-group alignment on sorted structure IDs; labels are computational conventions, not historical patent numbering.",
        "interpretation": "One consistent scaffold and one changed R-group column per substitution edge; not evidence of campaign chronology.",
    }
    if compute_metrics:
        result["metrics"] = graph_metrics(result["nodes"], result["edges"])
    return result
