"""Auditable, structure-only chemical-edit graphs.

``build_graph([{'id': 'source-id', 'smiles': '...'}, ...])`` returns only
JSON-serializable objects. Assay columns are deliberately never read. A jump
replaces one terminal, connected fragment at a single non-ring single bond;
hydrogen is a permitted zero-heavy-atom fragment. Matching is exact, including
stereochemistry, charge and isotopes. This is a structural rule, not a reaction
or a claim about historical synthesis order.

The rule is local: a connected component need not share one global series core.
The caller must audit series coherence before using a component as an environment.
"""

from __future__ import annotations

import hashlib
import itertools
from collections import Counter, defaultdict
from fractions import Fraction
from typing import Iterable

import networkx as nx
import rdkit
from rdkit import Chem


def heavy_atoms(mol: Chem.Mol) -> int:
    """Count real non-hydrogen atoms, excluding attachment dummies."""
    return sum(a.GetAtomicNum() > 1 for a in mol.GetAtoms())


def canonical_structure(mol: Chem.Mol) -> str:
    """Canonical SMILES plus enhanced stereo, excluding coordinates/atom labels."""
    params = Chem.SmilesWriteParams()
    params.canonical = True
    params.doIsomericSmiles = True
    return Chem.MolToCXSmiles(mol, params, Chem.CXSmilesFields.CX_ENHANCEDSTEREO)


def _parse(smiles: str, *, remove_hs: bool = True) -> Chem.Mol | None:
    params = Chem.SmilesParserParams()
    params.removeHs = remove_hs
    params.parseName = False
    return Chem.MolFromSmiles(smiles, params)


def _remove_hs(mol: Chem.Mol) -> Chem.Mol:
    params = Chem.RemoveHsParameters()
    params.showWarnings = False
    return Chem.RemoveHs(mol, params)


def normalize_structure(smiles: str) -> tuple[Chem.Mol, dict]:
    """Keep the largest carbon-containing fragment; never neutralize/tautomerize.

    Exact atom-map annotations are discarded as metadata. Removed salt fragments
    and ties are reported. Enhanced stereo survives normalization but is excluded
    conservatively from edit generation (RDKit molzip can lose stereo groups).
    """
    mol = _parse(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError("invalid_or_empty_smiles")
    if any(a.GetAtomicNum() == 0 or a.HasQuery() for a in mol.GetAtoms()):
        raise ValueError("input_contains_dummy_or_query_atom")
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    fragments = Chem.GetMolFrags(mol, asMols=True)
    organic = [f for f in fragments if any(a.GetAtomicNum() == 6 for a in f.GetAtoms())]
    candidates = organic or list(fragments)
    candidates.sort(key=lambda f: (-heavy_atoms(f), canonical_structure(f)))
    chosen = candidates[0]
    if heavy_atoms(chosen) == 0:
        raise ValueError("no_heavy_atom_parent")
    parent_key = canonical_structure(chosen)
    # Stable atom indices in witnesses refer to this canonical reparse.
    parent = _parse(parent_key)
    if parent is None:
        raise ValueError("canonical_reparse_failed")
    removed = [canonical_structure(f) for f in fragments]
    removed.remove(parent_key)
    return parent, {
        "input_fragment_count": len(fragments),
        "removed_fragments": sorted(removed),
        "largest_fragment_size_tie": sum(heavy_atoms(f) == heavy_atoms(chosen) for f in candidates) > 1,
    }


def reconstruct(core: str, variable: str) -> str:
    """Rejoin the two isotope-1 dummies and return the exact canonical product."""
    a, b = _parse(core, remove_hs=False), _parse(variable, remove_hs=False)
    if a is None or b is None:
        raise ValueError("invalid_fragment")
    params = Chem.MolzipParams()
    params.label = Chem.MolzipLabel.Isotope
    product = Chem.molzip(a, b, params)
    Chem.SanitizeMol(product)
    product = _remove_hs(product)
    Chem.AssignStereochemistry(product, cleanIt=True, force=True)
    return canonical_structure(product)


def _unsupported_stereo(mol: Chem.Mol) -> str | None:
    if mol.GetStereoGroups():
        return "enhanced_stereo_groups_not_supported_for_edits"
    allowed = {Chem.ChiralType.CHI_UNSPECIFIED, Chem.ChiralType.CHI_TETRAHEDRAL_CW,
               Chem.ChiralType.CHI_TETRAHEDRAL_CCW}
    if any(a.GetChiralTag() not in allowed for a in mol.GetAtoms()):
        return "non_tetrahedral_atom_stereo_not_supported_for_edits"
    return None


def _fragmentations(mol: Chem.Mol, max_variable: int, fraction: Fraction,
                    stats: Counter) -> list[dict]:
    """Index only fragments whose serialized witnesses exactly reconstruct parent."""
    key, n = canonical_structure(mol), heavy_atoms(mol)
    entries: dict[tuple[str, str], dict] = {}

    def retain(core: Chem.Mol, variable: Chem.Mol) -> None:
        cs, vs = heavy_atoms(core), heavy_atoms(variable)
        if cs * fraction.denominator < n * fraction.numerator or vs > max_variable:
            return
        core_s, var_s = canonical_structure(core), canonical_structure(variable)
        if (core_s, var_s) in entries:
            return
        try:
            if reconstruct(core_s, var_s) != key:
                stats["fragment_reconstruction_mismatch"] += 1
                return
        except (ValueError, RuntimeError):
            stats["fragment_reconstruction_error"] += 1
            return
        entries[(core_s, var_s)] = {
            "shared_core": core_s, "variable": var_s,
            "core_heavy_atoms": cs, "variable_heavy_atoms": vs,
            "reconstruction_verified": True,
        }

    for bond in mol.GetBonds():
        if bond.IsInRing() or bond.GetBondType() != Chem.BondType.SINGLE:
            continue
        if min(bond.GetBeginAtom().GetAtomicNum(), bond.GetEndAtom().GetAtomicNum()) <= 1:
            continue
        broken = Chem.FragmentOnBonds(mol, [bond.GetIdx()], addDummies=True, dummyLabels=[(1, 1)])
        parts = Chem.GetMolFrags(broken, asMols=True)
        if len(parts) != 2:
            raise AssertionError("single acyclic cut must yield exactly two parts")
        retain(parts[0], parts[1])
        retain(parts[1], parts[0])

    # Explicitly cut one ordinary H per atom; equivalent H positions deduplicate.
    # Deuterium/tritium are not substituted away by this shortcut.
    with_h = Chem.AddHs(mol)
    for atom in with_h.GetAtoms():
        if atom.GetAtomicNum() <= 1:
            continue
        hydrogens = [a for a in atom.GetNeighbors() if a.GetAtomicNum() == 1 and a.GetIsotope() == 0]
        if not hydrogens:
            continue
        bond = with_h.GetBondBetweenAtoms(atom.GetIdx(), hydrogens[0].GetIdx())
        broken = Chem.FragmentOnBonds(with_h, [bond.GetIdx()], addDummies=True, dummyLabels=[(1, 1)])
        parts = Chem.GetMolFrags(broken, asMols=True)
        core = next(p for p in parts if heavy_atoms(p) > 0)
        variable = next(p for p in parts if heavy_atoms(p) == 0)
        retain(_remove_hs(core), variable)
    return sorted(entries.values(), key=lambda x: (x["shared_core"], x["variable"]))


def _quantiles(values: list[int]) -> dict:
    values = sorted(values)
    if not values:
        return {}
    return {name: values[round((len(values) - 1) * q)]
            for name, q in [("min", 0), ("p25", .25), ("median", .5), ("p75", .75), ("max", 1)]}


def graph_metrics(nodes: list[dict], edges: list[dict], *, exact_depth_limit: int = 3000) -> dict:
    """Structure-only connected-component, branching and shortest-path depth metrics.

    Exact eccentricities are computed up to ``exact_depth_limit`` per component.
    Larger components use a deterministic double sweep and report only a lower
    bound; they must be audited separately before claiming sufficient depth.
    """
    graph = nx.Graph()
    graph.add_nodes_from(n["id"] for n in nodes)
    graph.add_edges_from((e["source"], e["target"]) for e in edges)
    comps = sorted((sorted(c) for c in nx.connected_components(graph)), key=lambda c: (-len(c), c[0]))
    result = []
    for i, component in enumerate(comps):
        sub = graph.subgraph(component)
        exact = len(component) <= exact_depth_limit
        if exact:
            ecc = {}
            for node in component:
                ecc[node] = max(nx.single_source_shortest_path_length(sub, node).values())
            diameter, radius = max(ecc.values()), min(ecc.values())
            root = min(n for n, e in ecc.items() if e == diameter)
        else:
            first = nx.single_source_shortest_path_length(sub, component[0])
            root = min(n for n, d in first.items() if d == max(first.values()))
            second = nx.single_source_shortest_path_length(sub, root)
            diameter, radius, ecc = max(second.values()), None, {}
        distances = dict(nx.single_source_shortest_path_length(sub, root))
        furthest = min(n for n, d in distances.items() if d == max(distances.values()))
        degrees = [sub.degree(n) for n in component]
        result.append({
            "component": i, "node_ids": component, "nodes": len(component),
            "edges": sub.number_of_edges(), "diameter": diameter if exact else None,
            "diameter_lower_bound": diameter, "radius": radius, "depth_exact": exact,
            "degree": _quantiles(degrees), "mean_degree": sum(degrees) / len(degrees),
            "leaf_nodes": sum(d == 1 for d in degrees),
            "branch_nodes_degree_at_least_3": sum(d >= 3 for d in degrees),
            "structure_only_peripheral_root": root,
            "peripheral_root_distance_histogram": dict(sorted(Counter(distances.values()).items())),
            "diameter_path": nx.shortest_path(sub, root, furthest),
            "node_eccentricities": ecc,
        })
    return {
        "nodes": len(nodes), "edges": len(edges), "components": result,
        "component_count": len(comps), "largest_component_nodes": len(comps[0]) if comps else 0,
        "isolated_nodes": sum(len(c) == 1 for c in comps),
        "edit_kind_counts": dict(Counter(e["edit"]["kind"] for e in edges)),
        "caution": "Components and graph depth are structural; neither identifies historical campaigns or decision order.",
    }


def build_graph(records: Iterable[dict], *, max_variable_heavy_atoms: int = 8,
                min_core_fraction: float = 2 / 3, include_stereo_flips: bool = True,
                compute_metrics: bool = True, exact_depth_limit: int = 3000) -> dict:
    """Build undirected edit edges from id/SMILES fields only.

    Nodes have stable structure-hash ``id``, ``smiles`` (CXSMILES if needed),
    ``source_ids`` and ``heavy_atoms``. Edges have ``source``, ``target`` and
    ``edit``; replacement edit witnesses retain shared core and both variables.
    All witnesses passed exact endpoint reconstruction before entering the graph.
    Inputs with the same structure are aliased, not exposed as separate actions.
    """
    if max_variable_heavy_atoms < 0:
        raise ValueError("max_variable_heavy_atoms must be nonnegative")
    fraction = Fraction(min_core_fraction).limit_denominator(1_000_000)
    if not 0 < fraction <= 1:
        raise ValueError("min_core_fraction must be in (0, 1]")
    stats = Counter()
    molecules, node_data, input_map, exclusions = {}, {}, [], []
    for index, record in enumerate(records):
        source_id, smiles = str(record["id"]), str(record["smiles"])
        try:
            mol, normalization = normalize_structure(smiles)
        except (ValueError, RuntimeError) as exc:
            exclusions.append({"input_index": index, "source_id": source_id, "reason": str(exc)})
            continue
        key = canonical_structure(mol)
        node_id = "mol_" + hashlib.sha256(key.encode()).hexdigest()[:20]
        reason = _unsupported_stereo(mol)
        if any(a.GetNumRadicalElectrons() for a in mol.GetAtoms()):
            reason = "radical_parent_not_supported_for_edits"
        molecules[node_id] = mol
        if node_id not in node_data:
            node_data[node_id] = {
                "id": node_id, "smiles": key, "source_ids": [],
                "heavy_atoms": heavy_atoms(mol), "formal_charge": Chem.GetFormalCharge(mol),
                "edit_exclusion_reason": reason,
            }
        node_data[node_id]["source_ids"].append(source_id)
        input_map.append({"input_index": index, "source_id": source_id, "node_id": node_id,
                          "normalization": normalization})
    nodes = [node_data[k] for k in sorted(node_data)]
    for node in nodes:
        node["source_ids"] = sorted(set(node["source_ids"]))

    constitutions = {}
    for node in nodes:
        mol = Chem.Mol(molecules[node["id"]])
        Chem.RemoveStereochemistry(mol)
        constitutions[node["id"]] = canonical_structure(mol)
    by_core = defaultdict(list)
    for node in nodes:
        if node["edit_exclusion_reason"]:
            stats[node["edit_exclusion_reason"]] += 1
            continue
        for fragment in _fragmentations(molecules[node["id"]], max_variable_heavy_atoms, fraction, stats):
            by_core[fragment["shared_core"]].append((node["id"], fragment))
            stats["indexed_reconstructable_fragmentations"] += 1
    stats["distinct_shared_core_keys"] = len(by_core)

    edge_data = {}
    for core in sorted(by_core):
        entries = sorted(by_core[core], key=lambda x: (x[0], x[1]["variable"]))
        for (a, fa), (b, fb) in itertools.combinations(entries, 2):
            stats["within_core_candidate_pairs"] += 1
            if a == b or fa["variable"] == fb["variable"]:
                continue
            # Pure stereoisomers may differ only within the removed substituent;
            # they must not bypass the explicitly one-center stereoflip rule.
            if constitutions[a] == constitutions[b]:
                continue
            witness = {
                "shared_core": core, "source_variable": fa["variable"],
                "target_variable": fb["variable"], "core_heavy_atoms": fa["core_heavy_atoms"],
                "source_variable_heavy_atoms": fa["variable_heavy_atoms"],
                "target_variable_heavy_atoms": fb["variable_heavy_atoms"],
                "source_core_fraction": fa["core_heavy_atoms"] / node_data[a]["heavy_atoms"],
                "target_core_fraction": fb["core_heavy_atoms"] / node_data[b]["heavy_atoms"],
                "reconstruction_verified": True,
            }
            edge = edge_data.setdefault((a, b), {"source": a, "target": b,
                "edit": {"kind": "single_substituent_replacement", "witnesses": []}})
            edge["edit"]["witnesses"].append(witness)

    if include_stereo_flips:
        by_smiles = {n["smiles"]: n["id"] for n in nodes if not n["edit_exclusion_reason"]}
        for node in nodes:
            if node["edit_exclusion_reason"]:
                continue
            for atom in molecules[node["id"]].GetAtoms():
                if atom.GetChiralTag() not in {Chem.ChiralType.CHI_TETRAHEDRAL_CW,
                                               Chem.ChiralType.CHI_TETRAHEDRAL_CCW}:
                    continue
                mutant = Chem.Mol(molecules[node["id"]])
                mutant.GetAtomWithIdx(atom.GetIdx()).InvertChirality()
                target = by_smiles.get(canonical_structure(mutant))
                if target is None or node["id"] >= target:
                    continue
                edge_data[(node["id"], target)] = {
                    "source": node["id"], "target": target,
                    "edit": {"kind": "single_tetrahedral_stereocenter_flip",
                             "source_atom_index": atom.GetIdx(), "reconstruction_verified": True},
                }
    edges = [edge_data[k] for k in sorted(edge_data)]
    for edge in edges:
        if "witnesses" in edge["edit"]:
            edge["edit"]["witnesses"].sort(key=lambda w: (-w["core_heavy_atoms"], w["shared_core"],
                                                         w["source_variable"], w["target_variable"]))
            edge["edit"]["involves_hydrogen"] = any(
                min(w["source_variable_heavy_atoms"], w["target_variable_heavy_atoms"]) == 0
                for w in edge["edit"]["witnesses"])
    aliases = defaultdict(set)
    for row in input_map:
        aliases[row["source_id"]].add(row["node_id"])
    result = {
        "schema_version": "medchem-edit-graph/1", "nodes": nodes, "edges": edges,
        "input_map": input_map,
        "source_id_to_node": {k: next(iter(v)) for k, v in sorted(aliases.items()) if len(v) == 1},
        "source_id_conflicts": {k: sorted(v) for k, v in sorted(aliases.items()) if len(v) > 1},
        "exclusions": exclusions, "diagnostics": dict(stats),
        "rules": {
            "max_variable_heavy_atoms": max_variable_heavy_atoms,
            "min_core_fraction": str(fraction), "hydrogen_substitutions": True,
            "single_tetrahedral_stereocenter_flips": include_stereo_flips,
            "attachment": "one acyclic single bond; one terminal connected variable",
            "stereo": "exact stereo-bearing core; enhanced/non-tetrahedral stereo excluded from edits",
            "normalization": "largest carbon-containing fragment; no charge or tautomer normalization; isotopes retained",
            "reconstruction": "every serialized core/variable pair exactly reconstructs its normalized endpoint",
            "global_series_coherence": "not guaranteed; requires an independent series-core audit",
            "rdkit_version": rdkit.__version__, "networkx_version": nx.__version__,
        },
    }
    if compute_metrics:
        result["metrics"] = graph_metrics(nodes, edges, exact_depth_limit=exact_depth_limit)
    return result


def validate_reconstructions(result: dict) -> dict:
    """Independently recheck every serialized edge witness, including stereo flips."""
    nodes = {n["id"]: n for n in result["nodes"]}
    endpoint_checks, errors = 0, []
    for edge in result["edges"]:
        source, target = nodes[edge["source"]], nodes[edge["target"]]
        edit = edge["edit"]
        if edit["kind"] == "single_tetrahedral_stereocenter_flip":
            mol = _parse(source["smiles"])
            mol.GetAtomWithIdx(edit["source_atom_index"]).InvertChirality()
            endpoint_checks += 1
            if canonical_structure(mol) != target["smiles"]:
                errors.append({"source": source["id"], "target": target["id"], "kind": edit["kind"]})
        else:
            for witness in edit["witnesses"]:
                for label, node in [("source", source), ("target", target)]:
                    endpoint_checks += 1
                    try:
                        valid = reconstruct(witness["shared_core"], witness[label + "_variable"]) == node["smiles"]
                    except (ValueError, RuntimeError):
                        valid = False
                    if not valid:
                        errors.append({"source": source["id"], "target": target["id"], "endpoint": label})
    return {"endpoint_checks": endpoint_checks, "errors": errors, "passed": not errors}
