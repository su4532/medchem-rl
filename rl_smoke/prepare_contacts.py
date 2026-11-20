"""Build a residue-contact smoke task from two exact-matched X-ray complexes.

The initial complex supplies all policy-visible geometry. The second complex is
private scoring evidence. Contact labels are geometric annotations of deposited
experimental coordinates, not measured binding energies or an assay surrogate.
"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / ".deps"))
import numpy as np
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from rdkit import Chem

HEAVY = dict(ALA=5, ARG=11, ASN=8, ASP=8, CYS=6, GLN=9, GLU=9, GLY=4,
             HIS=10, ILE=8, LEU=8, LYS=9, MET=8, PHE=11, PRO=7, SER=6,
             THR=7, TRP=14, TYR=12, VAL=7)


def atoms(pid, ligand):
    d = MMCIF2Dict(str(HERE / "structures" / (pid + ".cif")))
    assert d["_exptl.method"] == ["X-RAY DIFFRACTION"]
    keys = ["group_PDB", "type_symbol", "auth_atom_id", "label_alt_id", "auth_comp_id", "auth_asym_id",
            "auth_seq_id", "pdbx_PDB_ins_code", "Cartn_x", "Cartn_y", "Cartn_z", "occupancy", "pdbx_PDB_model_num"]
    residues, ligand_atoms = {}, []
    for values in zip(*(d["_atom_site." + k] for k in keys)):
        a = dict(zip(keys, values))
        if a["auth_asym_id"] != "A" or a["pdbx_PDB_model_num"] != "1" or a["type_symbol"] in ("H", "D"):
            continue
        if a["label_alt_id"] not in (".", "A") or float(a["occupancy"]) < 0.99:
            continue
        xyz = np.array([float(a[k]) for k in ("Cartn_x", "Cartn_y", "Cartn_z")])
        if a["group_PDB"] == "HETATM" and a["auth_comp_id"] == ligand:
            ligand_atoms.append(xyz)
        elif a["group_PDB"] == "ATOM" and a["pdbx_PDB_ins_code"] in ("?", "."):
            key = int(a["auth_seq_id"])
            record = residues.setdefault(key, {"name": a["auth_comp_id"], "atoms": {}})
            assert record["name"] == a["auth_comp_id"]
            record["atoms"][a["auth_atom_id"]] = xyz
    assert ligand_atoms
    ligand_atoms = np.stack(ligand_atoms)
    for r in residues.values():
        r["complete"] = len(r["atoms"]) >= HEAVY.get(r["name"], 10000) and "CA" in r["atoms"]
        r["distance"] = float(np.linalg.norm(np.stack(list(r["atoms"].values()))[:, None] - ligand_atoms[None, :], axis=-1).min())
    return residues, ligand_atoms


def main():
    matches = json.loads((HERE / "structures/pim1-ligand-matches.json").read_text())
    chosen = {p: next(m for m in matches if m["pdb_id"] == p and m["exact_match"]) for p in ("5DIA", "5V80")}
    env = json.loads((HERE / "data/pim1.json").read_text())
    node_map = {n["id"]: n for n in env["nodes"]}
    for m in chosen.values():
        assert Chem.MolToSmiles(Chem.MolFromSmiles(node_map[m["node_id"]]["smiles"])) == m["smiles"]
    all_entries = [e for r in json.loads((HERE / "structures/pim1-entries.json").read_text()) for e in r["data"]["entries"]]
    for pid in chosen:
        e = next(e for e in all_entries if e["rcsb_id"] == pid)
        assert any("P11309" in (p["rcsb_polymer_entity_container_identifiers"]["uniprot_ids"] or [])
                   and "A" in p["rcsb_polymer_entity_container_identifiers"]["auth_asym_ids"] for p in e["polymer_entities"])
    ref, ref_lig = atoms("5DIA", "5E6")
    target, target_lig = atoms("5V80", "971")
    assert len(ref_lig) == Chem.MolFromSmiles(chosen["5DIA"]["smiles"]).GetNumHeavyAtoms()
    assert len(target_lig) == Chem.MolFromSmiles(chosen["5V80"]["smiles"]).GetNumHeavyAtoms()
    aligned = [k for k in ref if k in target]
    assert all(ref[k]["name"] == target[k]["name"] for k in aligned)
    universe = sorted(k for k, r in ref.items() if r["distance"] <= 6.0)
    sites = [k for k in universe if ref[k]["complete"] and k in target and target[k]["complete"]]
    assert len(sites) >= 12
    centroid = ref_lig.mean(axis=0)
    public = {"target": "human PIM1", "contact_definition": "Any ligand heavy atom within 4.0 angstrom of any heavy atom in the named protein residue.",
        "reference_ligand_smiles": chosen["5DIA"]["smiles"], "evaluation_ligand_smiles": chosen["5V80"]["smiles"],
        "site_selection": "Residues within 6 angstrom of the reference ligand; incomplete residues masked.",
        "residues": [{"id": str(k), "amino_acid": ref[k]["name"],
                      "reference_min_distance_A": round(ref[k]["distance"], 3),
                      "reference_CA_relative_A": np.round(ref[k]["atoms"]["CA"] - centroid, 3).tolist(),
                      "initial_probability": 0.9 if ref[k]["distance"] <= 4.0 else 0.1} for k in sites],
        "task": "After the assay selections, revise contact probabilities for the evaluation ligand using the reference site and revealed SAR. The evaluation ligand's structure coordinates and true contact labels are hidden."}
    labels = [int(target[k]["distance"] <= 4.0) for k in sites]
    baseline = [r["initial_probability"] for r in public["residues"]]
    initial_brier = float(np.mean((np.array(labels) - baseline) ** 2))
    record = {"public": public, "labels": labels, "initial_brier": initial_brier,
        "constant_half_brier": 0.25, "start_node": chosen["5DIA"]["node_id"],
        "evaluation_node": chosen["5V80"]["node_id"], "pdb_matches": chosen,
        "masked_residues": sorted(set(universe) - set(sites)), "mapped_common_residues": len(aligned),
        "mapping": "Exact same residue identity at common author residue numbers on UniProt P11309 chain A. Residue-level any-heavy-atom contacts do not require cross-ligand atom numbering.",
        "qualification": "One withheld analog complex: a contact-hypothesis plumbing experiment, not evidence of generalization, coordinate refinement, or binding-free-energy accuracy.",
        "input_hashes": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in [HERE / 'structures/5DIA.cif', HERE / 'structures/5V80.cif']}}
    (HERE / "data/contacts.private.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({"sites": len(sites), "masked": record["masked_residues"], "reference_contacts": sum(q > .5 for q in baseline),
                      "target_contacts": sum(labels), "initial_brier": initial_brier, "pdbs": list(chosen)}))


if __name__ == "__main__":
    main()
