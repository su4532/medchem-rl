#!/usr/bin/env python3
"""Independent structural, measurement, and actual runtime audit of every environment.

The chemistry checks deliberately do not import the graph/series producer. In
particular, fragment assembly uses explicit atom/bond editing with tetrahedral
neighbor-order parity correction, not the producer's RDKit molzip operation.
All saved nodes, edges, and witnesses are checked, not a random edge sample.
Visual review is an additional, explicitly sampled human/agent inspection.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import re
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import networkx as nx
import rdkit
from rdkit import Chem
from rdkit.Chem import Draw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pilot"))
from medchem_env.runtime import Episode, InvalidAction, MeasuredPool  # Actual production API.


def parse(text, *, keep_h=False):
    p = Chem.SmilesParserParams()
    p.removeHs = not keep_h
    p.parseName = False
    mol = Chem.MolFromSmiles(text, p)
    if mol is None:
        raise ValueError("SMILES cannot be parsed")
    return mol


def canonical(mol):
    p = Chem.SmilesWriteParams()
    p.canonical, p.doIsomericSmiles = True, True
    return Chem.MolToCXSmiles(mol, p, Chem.CXSmilesFields.CX_ENHANCEDSTEREO)


def heavy(mol):
    return sum(a.GetAtomicNum() > 1 for a in mol.GetAtoms())


def without_stereo(text):
    mol = parse(text, keep_h=True)
    Chem.RemoveStereochemistry(mol)
    return canonical(mol)


def assemble(parts: list[str], mode="isotope"):
    """Join degree-one dummy pairs by explicit bond edits, with exact stereo.

    Atom maps on actual atoms are retained, then cleared only when all dummy
    labels have been consumed. Returns molecule and product attachment bonds.
    Charge, isotope, aromatic state, and all atom properties are copied by RDKit.
    """
    combined = parse(parts[0], keep_h=True)
    for part in parts[1:]:
        combined = Chem.CombineMols(combined, parse(part, keep_h=True))
    pairs = defaultdict(list)
    for a in combined.GetAtoms():
        if a.GetAtomicNum() == 0:
            label = a.GetIsotope() if mode == "isotope" else a.GetAtomMapNum()
            if label <= 0 or a.GetDegree() != 1:
                raise ValueError("dummy must have positive label and one neighbor")
            pairs[label].append(a.GetIdx())
    if not pairs and mode == "map" and len(parts) == 1:
        # A stereoisomer-only series can have its full constitution as Core and
        # zero R columns. Its identity and one-center flip are checked elsewhere.
        for atom in combined.GetAtoms():
            atom.SetAtomMapNum(0)
        hp = Chem.RemoveHsParameters()
        hp.showWarnings = False
        combined = Chem.RemoveHs(combined, hp)
        return combined, []
    if not pairs or any(len(v) != 2 for v in pairs.values()):
        raise ValueError("every attachment label must pair exactly twice")
    rw = Chem.RWMol(combined)
    substitutions, joins = {}, []
    for label, (da, db) in sorted(pairs.items()):
        aa = combined.GetAtomWithIdx(da).GetNeighbors()[0].GetIdx()
        ab = combined.GetAtomWithIdx(db).GetNeighbors()[0].GetIdx()
        ba, bb = combined.GetBondBetweenAtoms(da, aa), combined.GetBondBetweenAtoms(db, ab)
        if ba.GetBondType() != bb.GetBondType():
            raise ValueError("attachment bond types differ")
        if aa == ab or combined.GetBondBetweenAtoms(aa, ab):
            raise ValueError("invalid duplicate attachment")
        if mode == "isotope" and ba.GetBondType() != Chem.BondType.SINGLE:
            raise ValueError("attachment is not a single bond")
        substitutions[da], substitutions[db] = ab, aa
        joins.append((aa, ab))
        rw.AddBond(aa, ab, ba.GetBondType())
    # Compare each retained center's old neighbor order, with dummy replaced,
    # to the new order after removing all dummies. Odd permutation inverts tag.
    for atom in combined.GetAtoms():
        if atom.GetAtomicNum() == 0:
            continue
        old = [substitutions.get(a.GetIdx(), a.GetIdx()) for a in atom.GetNeighbors()]
        new = [a.GetIdx() for a in rw.GetAtomWithIdx(atom.GetIdx()).GetNeighbors()
               if a.GetIdx() not in substitutions]
        if len(set(old)) != len(old) or sorted(old) != sorted(new):
            raise ValueError("attachment changes unmatched atom neighbors")
        permutation = [new.index(x) for x in old]
        inversions = sum(permutation[i] > permutation[j]
                         for i in range(len(permutation)) for j in range(i + 1, len(permutation)))
        if inversions % 2 and atom.GetChiralTag() in (
            Chem.ChiralType.CHI_TETRAHEDRAL_CW, Chem.ChiralType.CHI_TETRAHEDRAL_CCW
        ):
            rw.GetAtomWithIdx(atom.GetIdx()).InvertChirality()
    # Double-bond stereo may reference a dummy. Save and replace those references.
    stereo = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx(), b.GetStereo(),
               [substitutions.get(i, i) for i in b.GetStereoAtoms()])
              for b in combined.GetBonds() if b.GetBeginAtomIdx() not in substitutions
              and b.GetEndAtomIdx() not in substitutions and b.GetStereoAtoms()]
    removed = sorted(substitutions)
    index = {i: i - sum(d < i for d in removed)
             for i in range(combined.GetNumAtoms()) if i not in substitutions}
    for i in reversed(removed):
        rw.RemoveAtom(i)
    for a, b, tag, neighbors in stereo:
        bond = rw.GetBondBetweenAtoms(index[a], index[b])
        bond.SetStereoAtoms(*[index[n] for n in neighbors])
        bond.SetStereo(tag)
    mol = rw.GetMol()
    Chem.SanitizeMol(mol)
    # Refresh directional single bonds from the restored E/Z references before
    # RemoveHs/AssignStereochemistry recompute stereo from bond directions.
    Chem.SetDoubleBondNeighborDirections(mol)
    for a in mol.GetAtoms():
        a.SetAtomMapNum(0)
    # Attachment bonds must remain actual graph bridges before H removal.
    attachments = []
    for a, b in joins:
        bond = mol.GetBondBetweenAtoms(index[a], index[b])
        attachments.append({"a": index[a], "b": index[b],
                            "single": bond.GetBondType() == Chem.BondType.SINGLE,
                            "ring": bond.IsInRing()})
    hp = Chem.RemoveHsParameters()
    hp.showWarnings = False
    mol = Chem.RemoveHs(mol, hp)
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    return mol, attachments


def audit_chemistry(data):
    errors, warnings, counts = [], [], Counter()
    nodes = {n["id"]: n for n in data["nodes"]}
    mols, keys = {}, set()
    if len(nodes) != len(data["nodes"]):
        errors.append({"kind": "duplicate_node_id"})
    for key, node in nodes.items():
        try:
            mol = parse(node["smiles"])
            mols[key] = mol
            structural = canonical(mol)
            if structural in keys:
                errors.append({"kind": "duplicate_structure", "node": key})
            keys.add(structural)
            if len(Chem.GetMolFrags(mol)) != 1 or any(a.GetAtomicNum() == 0 for a in mol.GetAtoms()):
                errors.append({"kind": "disconnected_or_query_node", "node": key})
            if structural != node["smiles"]:
                errors.append({"kind": "noncanonical_node_identity", "node": key})
            if key.startswith("mol_") and key != "mol_" + hashlib.sha256(structural.encode()).hexdigest()[:20]:
                errors.append({"kind": "structure_hash_mismatch", "node": key})
            if node.get("heavy_atoms", heavy(mol)) != heavy(mol):
                errors.append({"kind": "heavy_atom_count_mismatch", "node": key})
            if node.get("formal_charge", Chem.GetFormalCharge(mol)) != Chem.GetFormalCharge(mol):
                errors.append({"kind": "charge_mismatch", "node": key})
            # Independently apply the documented parent-selection rule to every
            # original source structure, rather than trust the producer's node.
            for record in node.get("measurement", {}).get("source_records", []):
                if not record.get("smiles"):
                    continue  # Older pilot schema did not keep original SMILES.
                original = parse(record["smiles"])
                for atom in original.GetAtoms():
                    atom.SetAtomMapNum(0)
                fragments = list(Chem.GetMolFrags(original, asMols=True))
                organic = [f for f in fragments if any(a.GetAtomicNum() == 6 for a in f.GetAtoms())]
                parents = sorted(organic or fragments, key=lambda f: (-heavy(f), canonical(f)))
                if len(parents) > 1 and heavy(parents[0]) == heavy(parents[1]):
                    errors.append({"kind": "ambiguous_equal_size_parent_fragments", "node": key,
                                   "source_id": record.get("id")})
                if canonical(parents[0]) != structural:
                    errors.append({"kind": "original_source_structure_identity_mismatch", "node": key,
                                   "source_id": record.get("id")})
                counts["original_source_structure_checks"] += 1
            undefined = sum(label == "?" for _, label in Chem.FindMolChiralCenters(
                mol, includeUnassigned=True, useLegacyImplementation=False))
            if undefined:
                counts["nodes_with_undefined_tetrahedral_stereo"] += 1
            counts["nodes_checked"] += 1
        except Exception as exc:
            errors.append({"kind": "node_error", "node": key, "error": str(exc)})
    graph = nx.Graph()
    graph.add_nodes_from(nodes)
    series = data.get("metadata", {}).get("series_audit", data.get("series_audit", {}))
    query = Chem.MolFromSmarts(series.get("core_smarts", ""))
    rows = series.get("R_group_rows", {})
    if query is None or query.GetNumAtoms() == 0:
        errors.append({"kind": "missing_fixed_core"})
    if set(rows) != set(nodes):
        errors.append({"kind": "R_group_row_coverage", "missing": sorted(set(nodes) - set(rows)),
                       "extra_count": len(set(rows) - set(nodes))})
    for key, mol in mols.items():
        if query is not None and not mol.HasSubstructMatch(query, useChirality=True):
            errors.append({"kind": "fixed_core_not_present", "node": key})
        if key not in rows:
            continue
        try:
            row = rows[key]
            if "Core" not in row:
                raise ValueError("Core absent")
            for label, text in row.items():
                part = parse(text, keep_h=True)
                if len(Chem.GetMolFrags(part)) != 1:
                    raise ValueError("disconnected R group")
                if label != "Core" and sum(a.GetAtomicNum() == 0 for a in part.GetAtoms()) != 1:
                    raise ValueError("R group has multiple attachments")
            rebuilt, attachments = assemble([row[k] for k in sorted(row)], "map")
            if canonical(rebuilt) != canonical(mol):
                raise ValueError("R-group assembly differs from exact endpoint")
            # Fixed R-group decomposition may place an unchanged carbonyl O
            # outside the core. It is a one-attachment group even though its bond
            # is double. Only the actually edited local witness must be single.
            if any(x["ring"] for x in attachments):
                raise ValueError("nonterminal R-group attachment")
            counts["R_group_assemblies_checked"] += 1
        except Exception as exc:
            errors.append({"kind": "R_group_error", "node": key, "error": str(exc)})
    reconstruction_cache = {}
    for eindex, edge in enumerate(data["edges"]):
        a, b = edge["source"], edge["target"]
        ctx = {"edge_index": eindex, "source": a, "target": b}
        if a not in mols or b not in mols or a == b:
            errors.append({"kind": "invalid_edge_endpoints", **ctx})
            continue
        if graph.has_edge(a, b):
            errors.append({"kind": "duplicate_edge", **ctx})
        graph.add_edge(a, b)
        try:
            edit = edge["edit"]
            kind = edit["kind"]
            counts[kind] += 1
            ra, rb = rows.get(a), rows.get(b)
            if not ra or not rb:
                raise ValueError("edge lacks R-group rows")
            labels = (set(ra) | set(rb)) - {"Core"}
            if kind == "single_tetrahedral_stereocenter_flip":
                possible = []
                for atom in mols[a].GetAtoms():
                    if atom.GetChiralTag() not in (Chem.ChiralType.CHI_TETRAHEDRAL_CW,
                                                  Chem.ChiralType.CHI_TETRAHEDRAL_CCW):
                        continue
                    changed = Chem.Mol(mols[a])
                    changed.GetAtomWithIdx(atom.GetIdx()).InvertChirality()
                    if canonical(changed) == canonical(mols[b]):
                        possible.append(atom.GetIdx())
                if not possible or edit.get("source_atom_index") not in possible:
                    raise ValueError("not exactly one explicitly identified tetrahedral flip")
                if set(ra) != set(rb) or any(without_stereo(ra[k]) != without_stereo(rb[k]) for k in ra):
                    raise ValueError("stereoflip changes constitutional R-group assignment")
                continue
            if kind != "single_substituent_replacement":
                raise ValueError("unrecognized edge kind")
            if without_stereo(nodes[a]["smiles"]) == without_stereo(nodes[b]["smiles"]):
                raise ValueError("pure stereo change disguised as substituent replacement")
            if ra["Core"] != rb["Core"]:
                raise ValueError("fixed labeled scaffold changed")
            changed_labels = [k for k in labels if ra.get(k) != rb.get(k)]
            if len(changed_labels) != 1:
                raise ValueError(f"hidden multisite change: {len(changed_labels)} R-group columns")
            declared = edge.get("series_edit", {}).get("changed_R_label")
            if declared is not None and declared != changed_labels[0]:
                raise ValueError("reported R-group changed label is wrong")
            if not edit.get("witnesses"):
                raise ValueError("no replacement witnesses")
            for windex, w in enumerate(edit["witnesses"]):
                core = parse(w["shared_core"], keep_h=True)
                if query is not None and not core.HasSubstructMatch(query, useChirality=True):
                    raise ValueError("shared core excludes fixed series scaffold")
                if len(Chem.GetMolFrags(core)) != 1 or sum(a.GetAtomicNum() == 0 for a in core.GetAtoms()) != 1:
                    raise ValueError("shared core is disconnected or multiattachment")
                core_n = heavy(core)
                if w.get("core_heavy_atoms", core_n) != core_n:
                    raise ValueError("declared shared-core size mismatch")
                for side, node_id in (("source", a), ("target", b)):
                    variable = parse(w[side + "_variable"], keep_h=True)
                    vn = heavy(variable)
                    if len(Chem.GetMolFrags(variable)) != 1 or sum(x.GetAtomicNum() == 0 for x in variable.GetAtoms()) != 1:
                        raise ValueError("variable is disconnected or multiattachment")
                    if vn > 8 or 3 * core_n < 2 * heavy(mols[node_id]):
                        raise ValueError("eight-atom/two-thirds limit violated")
                    if vn == 0 and not (variable.GetNumAtoms() == 2 and any(
                        x.GetAtomicNum() == 1 and x.GetIsotope() == 0 for x in variable.GetAtoms())):
                        raise ValueError("zero-heavy fragment is not ordinary hydrogen")
                    if w.get(side + "_variable_heavy_atoms", vn) != vn:
                        raise ValueError("declared variable size mismatch")
                    key = (w["shared_core"], w[side + "_variable"])
                    if key not in reconstruction_cache:
                        rebuilt, attachment = assemble(list(key))
                        reconstruction_cache[key] = (canonical(rebuilt), attachment)
                    rebuilt_key, attachment = reconstruction_cache[key]
                    if rebuilt_key != nodes[node_id]["smiles"]:
                        raise ValueError("independent assembly differs in structure/stereo/charge/isotope")
                    if len(attachment) != 1 or attachment[0]["ring"] or not attachment[0]["single"]:
                        raise ValueError("edit is not a single acyclic single bond")
                    counts["witness_endpoint_checks"] += 1
                counts["witnesses_checked"] += 1
        except Exception as exc:
            errors.append({"kind": "edge_error", **ctx, "error": str(exc)})
    counts["edges_checked"] = len(data["edges"])
    counts["connected_components"] = nx.number_connected_components(graph)
    if counts["connected_components"] != 1:
        errors.append({"kind": "environment_disconnected", "components": counts["connected_components"]})
    if graph.number_of_nodes() < 2:
        warnings.append("Singleton environment offers no selection action.")
    return {"passed": not errors, "counts": dict(counts), "errors": errors, "warnings": warnings}


UNITS = {"M": 1., "mM": 1e-3, "uM": 1e-6, "µM": 1e-6, "μM": 1e-6,
         "nM": 1e-9, "pM": 1e-12, "fM": 1e-15}


def pvalue(value, unit):
    value = float(value)
    if value <= 0 or not math.isfinite(value) or unit not in UNITS:
        raise ValueError("invalid positive concentration or unknown unit")
    return -math.log10(value * UNITS[unit])


def close(a, b):
    return math.isclose(float(a), float(b), rel_tol=1e-8, abs_tol=1e-8)


def audit_measurements(data):
    errors, warnings, counts = [], [], Counter()
    source_metadata = data.get("metadata", {}).get("source_metadata", {})
    grouping = source_metadata.get("grouping", {})
    if "missing_assay" in source_metadata.get("qualification", ""):
        errors.append({"error": "environment has no explicitly resolved assay identity"})
    for field, fallback, low, high in (("pH", "pH", -2., 16.), ("temperature_c", "temperature", -100., 200.)):
        value = source_metadata.get(field, grouping.get(fallback, ""))
        try:
            numeric = float(value)
        except (ValueError, TypeError):
            continue
        if not math.isfinite(numeric) or not low <= numeric <= high:
            errors.append({"error": "source condition requires adjudication before pooling", "field": field, "value": value})
    for node in data["nodes"]:
        m, nid = node.get("measurement", {}), node["id"]
        try:
            exact, lo, hi = (m.get(k) for k in ("p_activity", "p_activity_lower", "p_activity_upper"))
            rel = m.get("relation", "=")
            if exact is not None and (not math.isfinite(exact) or rel != "="):
                raise ValueError("exact value nonfinite or attached to censored relation")
            if exact is None and lo is None and hi is None:
                raise ValueError("no experimental outcome")
            if lo is not None and hi is not None and lo > hi:
                raise ValueError("reversed pActivity interval")
            for val in (lo, hi):
                if val is not None and not math.isfinite(val):
                    raise ValueError("nonfinite bound")
            if exact is not None and ((lo is not None and exact < lo) or (hi is not None and exact > hi)):
                raise ValueError("exact outside declared bounds")
            records = m.get("source_records", [])
            if not records:
                warnings.append({"node": nid, "kind": "no_raw_source_records"})
            compound_ids = {r.get("source_compound_id") for r in records if r.get("source_compound_id") is not None}
            if len(compound_ids) > 1:
                raise ValueError("multiple original compound IDs merged without resolved identity adjudication")
            raw_exact, raw_lower, raw_upper, strict_lower, strict_upper = [], [], [], [], []
            for r in records:
                for field in ("structure_qualification", "cross_source_structure_discrepancy", "cross_source_discrepancy",
                              "unit_qualification", "source_condition_qualification"):
                    if r.get(field):
                        raise ValueError("quarantined source record emitted: " + field)
                v = r.get("value", r.get("value_nM", r.get("value_nm")))
                u = r.get("unit", "nM" if "value_nM" in r or "value_nm" in r else None)
                relation = r.get("relation", "=")
                if v is None or u is None:
                    warnings.append({"node": nid, "kind": "unparsed_source_record", "keys": sorted(r)})
                    continue
                p = pvalue(v, u)
                if r.get("endpoint") is not None and m.get("endpoint") is not None and r["endpoint"] != m["endpoint"]:
                    raise ValueError("mixed source endpoint types within one oracle value")
                if r.get("original_value_text") is not None:
                    raw = str(r["original_value_text"]).strip().replace("≤", "<=").replace("≥", ">=")
                    match = re.fullmatch(r"(<=|>=|<|>|=)?\s*([+\-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+\-]?\d+)?)", raw)
                    if not match or not close(float(match.group(2)), v) or (match.group(1) or "=") != relation:
                        raise ValueError("parsed value/relation disagrees with original source text")
                if relation == "=":
                    raw_exact.append(p)
                elif relation in ("<", "<=", "≤"):
                    raw_lower.append(p)
                    if relation == "<":
                        strict_lower.append(p)
                elif relation in (">", ">=", "≥"):
                    raw_upper.append(p)
                    if relation == ">":
                        strict_upper.append(p)
                else:
                    warnings.append({"node": nid, "kind": "unrecognized_source_relation", "relation": relation})
                counts["raw_records_checked"] += 1
            if m.get("original_value") is not None and m.get("original_unit"):
                p = pvalue(m["original_value"], m["original_unit"])
                if exact is not None and not close(exact, p):
                    raise ValueError("original concentration disagrees with exact pActivity")
            # The producer's measurement.relation denotes the pActivity interval;
            # original concentration direction is retained in source_records.
            if raw_lower and (lo is None or not close(lo, max(raw_lower))):
                raise ValueError("concentration upper bounds reverse incorrectly in pActivity")
            if raw_upper and (hi is None or not close(hi, min(raw_upper))):
                raise ValueError("concentration lower bounds reverse incorrectly in pActivity")
            expected_lower_strict = bool(raw_lower) and max(raw_lower) in strict_lower
            expected_upper_strict = bool(raw_upper) and min(raw_upper) in strict_upper
            if bool(m.get("p_activity_lower_strict", False)) != expected_lower_strict:
                raise ValueError("active lower-bound strictness is not preserved")
            if bool(m.get("p_activity_upper_strict", False)) != expected_upper_strict:
                raise ValueError("active upper-bound strictness is not preserved")
            if exact is None:
                expected_relation = ("interval" if raw_lower and raw_upper else
                                     ">" if expected_lower_strict else ">=" if raw_lower else
                                     "<" if expected_upper_strict else "<=")
                if rel != expected_relation:
                    raise ValueError("public pActivity relation weakens or reverses the active source bound")
            if len(raw_exact) == 1 and exact is not None and not close(exact, raw_exact[0]):
                raise ValueError("single raw exact value differs from oracle")
            if len(raw_exact) > 1:
                counts["nodes_with_repeated_exact_values"] += 1
                spread = max(raw_exact) - min(raw_exact)
                if spread > 1:
                    raise ValueError("source exact replicates disagree by more than tenfold")
                aggregation = m.get("aggregation", "").lower()
                if exact is not None:
                    if "median" in aggregation and "p" in aggregation:
                        expected = statistics.median(set(raw_exact) if "distinct" in aggregation else raw_exact)
                    elif "geometric" in aggregation or "mean p" in aggregation:
                        expected = statistics.mean(raw_exact)
                    elif all(close(raw_exact[0], x) for x in raw_exact):
                        expected = raw_exact[0]
                    else:
                        expected = None
                        warnings.append({"node": nid, "kind": "unknown_replicate_aggregation", "aggregation": aggregation})
                    if expected is not None and not close(exact, expected):
                        raise ValueError("replicate aggregation mismatch")
            if raw_lower and raw_upper and max(raw_lower) > min(raw_upper):
                raise ValueError("contradictory source measurement bounds")
            if raw_lower and raw_upper and max(raw_lower) == min(raw_upper) and (
                max(raw_lower) in strict_lower or min(raw_upper) in strict_upper
            ):
                raise ValueError("empty source interval caused by strict censoring at equal thresholds")
            if raw_exact and (any(p < max(raw_lower) for p in raw_exact) if raw_lower else False):
                raise ValueError("exact source replicate contradicts lower pActivity bound")
            if raw_exact and (any(p > min(raw_upper) for p in raw_exact) if raw_upper else False):
                raise ValueError("exact source replicate contradicts upper pActivity bound")
            if raw_exact and (any(p <= max(strict_lower) for p in raw_exact) if strict_lower else False):
                raise ValueError("exact source replicate contradicts strict lower pActivity bound")
            if raw_exact and (any(p >= min(strict_upper) for p in raw_exact) if strict_upper else False):
                raise ValueError("exact source replicate contradicts strict upper pActivity bound")
            counts["exact_nodes" if exact is not None else "censored_nodes"] += 1
            counts["nodes_checked"] += 1
        except Exception as exc:
            errors.append({"node": nid, "error": str(exc)})
    return {"passed": not errors, "counts": dict(counts), "errors": errors, "warnings": warnings}


def audit_runtime(data):
    errors, counts = [], Counter()
    try:
        pool = MeasuredPool(data)
        episode = Episode(pool, budget=len(pool.nodes) + 1, start_id=pool.starts[0])
        # A sentinel added to arbitrary source fields must never appear publicly.
        injected = copy.deepcopy(data)
        sentinel = "PRIVATE_ASSAY_SENTINEL_8317"
        injected.setdefault("metadata", {})["private_audit_sentinel"] = sentinel
        for n in injected["nodes"]:
            n["private_audit_sentinel"] = sentinel
        for e in injected["edges"]:
            e["edit"]["private_audit_sentinel"] = sentinel
            for w in e["edit"].get("witnesses", []):
                w["private_audit_sentinel"] = sentinel
        if sentinel in json.dumps(Episode(MeasuredPool(injected), budget=len(pool.nodes) + 1,
                                         start_id=pool.starts[0]).observation()):
            raise AssertionError("arbitrary private metadata leaked")
        # Mutating EVERY unobserved outcome must not change the current public view.
        alternate = copy.deepcopy(data)
        for n in alternate["nodes"]:
            if n["id"] != episode.start_id:
                n["measurement"] = {"relation": "=", "p_activity": 100.123456}
        if Episode(MeasuredPool(alternate), budget=len(pool.nodes) + 1,
                   start_id=pool.starts[0]).observation() != episode.observation():
            raise AssertionError("unobserved outcome affects public initial observation")
        counts["private_label_invariance_checks"] += 1
        displayed_edges = set()
        while True:
            obs = episode.observation()
            seen = set(episode.selected_ids)
            assert {n["id"] for n in obs["observed"]} == seen
            for n in obs["observed"]:
                assert n["measurement"] == pool.nodes[n["id"]]["measurement"]
            assert {n["id"] for n in obs["available_actions"]} == (set(episode.frontier) if not obs["terminated"] else set())
            for n in obs["available_actions"]:
                assert set(n) == {"id", "smiles", "pool_degree", "edits_from_observed"}
                assert "measurement" not in n
                for edge in n["edits_from_observed"]:
                    assert edge["source"] in seen and edge["target"] == n["id"]
                    pair = tuple(sorted((edge["source"], edge["target"])))
                    if pair not in displayed_edges:
                        # The chemical audit checked both stored endpoints. Now
                        # check the actual public serialization preserves those
                        # fragment identities in observed→candidate orientation.
                        private_edges = pool.edges[pair]
                        assert len(private_edges) == 1
                        private = private_edges[0]
                        assert edge["edit"]["kind"] == private["edit"]["kind"]
                        forward = edge["source"] == private["source"]
                        public_ws = edge["edit"].get("witnesses", [])
                        private_ws = private["edit"].get("witnesses", [])
                        assert len(public_ws) == len(private_ws)
                        for public_w, private_w in zip(public_ws, private_ws):
                            assert public_w["shared_core"] == private_w["shared_core"]
                            for side, original_side in (("source", "source" if forward else "target"),
                                                        ("target", "target" if forward else "source")):
                                assert public_w[side + "_variable"] == private_w[original_side + "_variable"]
                                assert public_w[side + "_variable_heavy_atoms"] == private_w[original_side + "_variable_heavy_atoms"]
                        if private["edit"]["kind"] == "single_tetrahedral_stereocenter_flip":
                            center_key = "source_atom_index" if forward else "target_atom_index"
                            assert edge["edit"][center_key] == private["edit"]["source_atom_index"]
                        displayed_edges.add(pair)
                        counts["public_edge_directions_checked"] += 1
            expected_best = max((pool.nodes[n]["measurement"]["p_activity"] for n in seen
                                 if pool.nodes[n]["measurement"].get("p_activity") is not None), default=None)
            assert obs["best_p_activity"] == expected_best
            counts["observations_checked"] += 1
            # Unknown, repeated, and nonfrontier actions may never mutate state.
            for invalid in ["absent_node_8317", episode.start_id] + sorted(set(pool.nodes) - seen - set(episode.frontier))[:1]:
                old = episode.state()
                try:
                    episode.step(invalid)
                    raise AssertionError("invalid action accepted")
                except InvalidAction:
                    pass
                assert episode.state() == old
                counts["invalid_actions_rejected"] += 1
            if episode.termination_reason is not None:
                break
            action = episode.frontier[0]
            before = episode.best_p_activity
            transition = episode.step(action)
            after = episode.best_p_activity
            expected = max(0., after - before) if before is not None and after is not None else 0.
            assert close(transition["reward"], expected)
            assert transition["observation"]["query_count"] == counts["successful_steps"] + 1
            counts["successful_steps"] += 1
        assert set(episode.selected_ids) == set(pool.nodes), "not every node reachable by actual frontier actions"
        assert displayed_edges == set(pool.edges), "some public edge chemistry was not exercised"
        assert episode.termination_reason == "frontier_empty"
        assert Episode.restore(pool, episode.state()).state() == episode.state()
        for budget in (0, 1, min(5, len(pool.nodes) - 1)):
            bounded = Episode(pool, budget=budget, start_id=pool.starts[0])
            while bounded.termination_reason is None:
                bounded.step(bounded.frontier[0])
            assert bounded.query_count <= budget
            if budget < len(pool.nodes) - 1:
                assert bounded.query_count == budget and bounded.termination_reason == "budget_exhausted"
            assert not bounded.observation()["available_actions"]
            counts["budget_scenarios_checked"] += 1
        for start in pool.starts:
            assert pool.reachable(start) == set(pool.nodes)
            counts["declared_starts_reach_all_nodes"] += 1
    except Exception as exc:
        errors.append({"error": str(exc), "type": type(exc).__name__})
    return {"passed": not errors, "counts": dict(counts), "errors": errors,
            "scope": "Actual Episode API traversed all nodes; public observations checked after every step.",
            "known_limitations": ["pool_degree and frontier chemistry disclose historical pool topology by design; assay-label invariance is not topology masking.",
                                  "Only exact measurements contribute to reward; bounds are retained, not point-imputed."]}


def visual_candidates(data):
    """Deterministic risk-stratified selection. Selection is not visual approval."""
    nodes = {n["id"]: n for n in data["nodes"]}
    chosen = {}
    for i, e in enumerate(data["edges"]):
        edit = e["edit"]
        categories = [edit["kind"]]
        if edit.get("involves_hydrogen"):
            categories.append("hydrogen_substitution")
        for w in edit.get("witnesses", []):
            if max(w["source_variable_heavy_atoms"], w["target_variable_heavy_atoms"]) == 8:
                categories.append("eight_atom_boundary")
            if min(w.get("source_core_fraction", 1), w.get("target_core_fraction", 1)) < .72:
                categories.append("core_fraction_boundary")
        mols = [parse(nodes[e[k]]["smiles"]) for k in ("source", "target")]
        if any(a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED for m in mols for a in m.GetAtoms()):
            categories.append("stereo_present")
        if any(a.GetFormalCharge() for m in mols for a in m.GetAtoms()):
            categories.append("charged")
        if any(a.GetIsotope() for m in mols for a in m.GetAtoms()):
            categories.append("isotope_present")
        for category in categories:
            chosen.setdefault(category, i)
    return [{"edge_index": i, "categories": [c for c, j in chosen.items() if j == i]}
            for i in sorted(set(chosen.values()))]


def draw_review(data, directory):
    directory.mkdir(parents=True, exist_ok=True)
    nodes = {n["id"]: n for n in data["nodes"]}
    manifest = []
    for c in visual_candidates(data):
        i, categories = c["edge_index"], c["categories"]
        e = data["edges"][i]
        mols = [parse(nodes[e[k]]["smiles"]) for k in ("source", "target")]
        legends = [f"{data['environment_id']} edge {i} {k}\n{','.join(categories)}" for k in ("source", "target")]
        path = directory / f"edge-{i}.png"
        Draw.MolsToGridImage(mols, molsPerRow=2, subImgSize=(700, 500), legends=legends).save(path)
        manifest.append({**c, "path": str(path.resolve()), "edge": e,
                         "review_status": "pending_visual_inspection"})
    return manifest


def audit_file(path, out, *, draw=False):
    started = time.time()
    raw = path.read_bytes()
    data = json.loads(raw)
    result = {"environment": str(path.resolve()), "sha256": hashlib.sha256(raw).hexdigest(),
              "environment_id": data["environment_id"], "rdkit_version": rdkit.__version__,
              "validator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "independent_assembly": "explicit RWMol bond edits and tetrahedral neighbor permutation, no graph/series producer imports or molzip"}
    for name, fn in (("chemistry", audit_chemistry), ("measurements", audit_measurements), ("runtime", audit_runtime)):
        try:
            result[name] = fn(data)
        except Exception as exc:
            result[name] = {"passed": False, "errors": [{"error": str(exc), "type": type(exc).__name__}]}
    result["passed"] = all(result[k]["passed"] for k in ("chemistry", "measurements", "runtime"))
    if draw:
        result["visual_review_candidates"] = draw_review(data, out / "images" / path.stem)
    result["elapsed_seconds"] = round(time.time() - started, 3)
    out.mkdir(parents=True, exist_ok=True)
    (out / (path.stem + ".validation.json")).write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", type=Path)
    parser.add_argument("--directory", type=Path, default=ROOT / "bindingdb_campaigns/environments")
    parser.add_argument("--output", type=Path, default=ROOT / "bindingdb_campaigns/audits/chemistry")
    parser.add_argument("--draw", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Reuse only audits matching environment bytes AND current validator bytes")
    parser.add_argument("--progress-every", type=int, default=100)
    args = parser.parse_args()
    paths = args.paths or sorted(args.directory.glob("*.json"))
    paths = [p for p in paths if not p.name.endswith(".audit.json")]
    results, totals, disappeared = [], Counter(), []
    validator_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    for index, path in enumerate(paths, 1):
        if not path.exists():
            disappeared.append(str(path.resolve()))
            continue  # Builder may replace a pool's components during a live run.
        old_path = args.output / (path.stem + ".validation.json")
        result, reused = None, False
        try:
            if args.resume and old_path.exists():
                old = json.loads(old_path.read_text())
                if old.get("sha256") == hashlib.sha256(path.read_bytes()).hexdigest() and old.get("validator_sha256") == validator_hash:
                    result, reused = old, True
            if result is None:
                result = audit_file(path, args.output, draw=args.draw)
        except FileNotFoundError:
            disappeared.append(str(path.resolve()))
            continue
        results.append({**{k: result[k] for k in ("environment", "sha256", "environment_id", "passed", "elapsed_seconds")}, "reused_matching_audit": reused})
        for section in ("chemistry", "measurements", "runtime"):
            totals.update({section + "." + k: v for k, v in result[section].get("counts", {}).items()})
        if index % args.progress_every == 0 or index == len(paths) or not result["passed"]:
            print(json.dumps({"completed": index, "total": len(paths), **results[-1], "chemistry": result["chemistry"]["passed"],
                              "measurements": result["measurements"]["passed"], "runtime": result["runtime"]["passed"]}), flush=True)
    final_paths = args.paths or sorted(args.directory.glob("*.json"))
    final_paths = [p for p in final_paths if p.exists() and not p.name.endswith(".audit.json")]
    by_path = {r["environment"]: r for r in results}
    unmatched = []
    for p in final_paths:
        r = by_path.get(str(p.resolve()))
        try:
            current_hash = hashlib.sha256(p.read_bytes()).hexdigest()
        except FileNotFoundError:
            unmatched.append(str(p.resolve()))
            continue
        if not r or not r["passed"] or r["sha256"] != current_hash:
            unmatched.append(str(p.resolve()))
    summary = {"environment_count": len(results), "passed_count": sum(r["passed"] for r in results),
               "all_passed": bool(results) and all(r["passed"] for r in results), "results": results,
               "validator_sha256": validator_hash, "totals": dict(totals),
               "finished_at_unix": time.time(), "current_file_count": len(final_paths),
               "all_current_files_validated": bool(final_paths) and not unmatched,
               "current_unvalidated_or_failed_files": unmatched,
               "files_removed_during_run": disappeared}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "validation-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return 0 if summary["all_passed"] and summary["all_current_files_validated"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
