"""Trusted exporter. Explicit public allowlist; never copies a raw crystal file."""
import hashlib
import json
from pathlib import Path
import shutil

from . import VERSION


def save(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


INSTRUCTIONS = """Refine the predicted protein–ligand contact list using the supplied
predicted complex, ligand chemistry, protein construct sequences, and assay context.
Initial contacts and coordinates may be wrong. Assay potency is not a measured contact.
You may inspect the entire complex, write Python, use installed tools, and explore
any pocket radius. Network access and files outside the task/runtime are unavailable.
Use POCKET_INPUT for read-only inputs and POCKET_WORK for writable work. Shell calls
start in POCKET_WORK; files persist, shell variables do not. Python includes NumPy,
RDKit and Gemmi. Try: python "$POCKET_INPUT/geometry.py" pocket --radius 10
The 10 A view is only a convenience. No fixed pocket limits your output.

Submit a file in POCKET_WORK through the submit action. The JSON object must contain
only "interactions", a list of {"atom": "C0", "residue_group": "A:ALA12:SC",
"distance": 3.8}. Submit the complete list. You may add, remove or change any pair.
Distances must be finite, greater than zero and <=5 A. Do not repeat atom/group pairs.
Atoms use the supplied ligand IDs. Residue numbering is 1-based within each supplied
construct. BB means N/CA/C/O/OXT; SC means other heavy atoms. Distances are minimum
ligand-atom to residue-group heavy-atom distances. These are contact predictions;
editing coordinates is optional and final coordinates are not scored in this version.
Full sequence and all modeled heavy atoms are available, including noncontact residues.

Reward is the improvement over initial contacts in the mean of contact F1 and
distance-tolerant F1 (0.5 A tolerance), evaluated after termination. There is no
reward for making edits by themselves and no crystal feedback during exploration.
Invalid submissions consume an action and can be corrected while budget remains.
stop, or exhaustion of the action budget without a valid submission, retains the
initial list. A valid submission terminates immediately. Inspect task.json for budgets.
"""


def prepare(source, task_id, destination, assay_count=100, max_actions=32,
            command_seconds=30):
    import gemmi
    import numpy as np
    from rdkit import Chem
    from pose_contacts_protocol import prediction_contacts
    from pose_contacts_structures import atoms, xyz, BACKBONE

    source, dest = Path(source).resolve(), Path(destination).resolve()
    if assay_count not in (0, 1, 10, 100): raise ValueError("Use 0/1/10/100 assays")
    if max_actions < 1 or not 1 <= command_seconds <= 60: raise ValueError("Invalid budget")
    if dest.exists(): raise FileExistsError("Use a fresh episode directory")
    if dest.is_relative_to(source): raise ValueError("Keep new episodes outside frozen source")
    task_path = source / "private/tasks" / (task_id + ".json")
    task = json.loads(task_path.read_text())
    targets = json.loads((source / "fold-targets.private.json").read_text())
    target, = [t for t in targets if task_id in t["task_ids"]]
    folded, = list((source / "fold-jobs").glob("*/artifacts/" + target["name"] + ".cif"))
    initial, mapping = prediction_contacts(task, folded)
    original = json.loads((source / "private/initial-contacts" / (task_id + ".json")).read_text())
    if mapping["structure_sha256"] != original["mapping"]["structure_sha256"]:
        raise ValueError("Frozen predicted structure hash mismatch")
    if initial != original["interactions"]: raise ValueError("Initial contacts differ from frozen data")
    if len(task["assay_context"]) < assay_count: raise ValueError("Insufficient assays")

    public, private, work = dest / "input", dest / "evaluator", dest / "work"
    for d in (public, private, work): d.mkdir(parents=True)
    ligand = task["ligand"]
    # Whitelist chemical fields: omit CCD IDs, crystal atom names and private symmetry maps.
    chemistry = {k: ligand[k] for k in ("smiles", "mapped_smiles", "atom_ids", "bonds", "formal_charges")}
    chemistry["structure_atom_names"] = {a: a for a in ligand["atom_ids"]}
    save(public / "ligand.json", chemistry)
    save(public / "sequences.json", task["proteins"])
    (public / "protein.fasta").write_text("".join(
        f">{p['id']}\n{p['sequence']}\n" for p in task["proteins"]))
    save(public / "assays.json", task["assay_context"][:assay_count])
    save(public / "initial_contacts.json", {"interactions": initial})
    save(public / "task.json", {"version": VERSION, "assay_count": assay_count,
         "max_actions": max_actions, "command_seconds": command_seconds,
         "contact_cutoff_angstrom": 5, "default_view_radius_angstrom": 10,
         "output": "complete contact list", "reward": "mean F1 improvement over initial"})
    (public / "TASK.txt").write_text(INSTRUCTIONS)
    shutil.copyfile(Path(__file__).with_name("geometry.py"), public / "geometry.py")

    aa = atoms(gemmi.cif.read_file(str(folded)).sole_block())
    reverse = {v: k for k, v in mapping["mapping"].items()}
    chains = {p["id"] for p in task["proteins"]}
    structure = {"protein_atoms": [], "ligand_atoms": []}
    doc = gemmi.cif.Document(); block = doc.add_new_block("predicted_complex")
    fields = ["group_PDB", "id", "type_symbol", "label_atom_id", "label_alt_id",
              "label_comp_id", "label_asym_id", "label_entity_id", "label_seq_id",
              "Cartn_x", "Cartn_y", "Cartn_z", "occupancy", "B_iso_or_equiv",
              "auth_seq_id", "auth_asym_id", "pdbx_PDB_model_num"]
    loop = block.init_loop("_atom_site.", fields)
    for a in aa:
        chain = a["label_asym_id"]
        if chain not in chains | {"L"}: continue
        is_ligand = chain == "L"
        name = reverse[a["label_atom_id"]] if is_ligand else a["label_atom_id"]
        pos = 1 if is_ligand else int(a["label_seq_id"])
        res = "LIG" if is_ligand else a["label_comp_id"]
        coord = [float(v) for v in xyz(a)]
        if not np.isfinite(coord).all(): raise ValueError("Invalid coordinates")
        rec = {"id": name, "element": a["type_symbol"], "xyz": coord}
        if is_ligand: structure["ligand_atoms"].append(rec)
        else:
            part = "BB" if name in BACKBONE | {"OXT"} else "SC"
            rec.update(chain=chain, position=pos, residue=res, residue_group=f"{chain}:{res}{pos}:{part}")
            structure["protein_atoms"].append(rec)
        vals = ["HETATM" if is_ligand else "ATOM", str(len(structure['ligand_atoms']) + len(structure['protein_atoms'])),
                a["type_symbol"], name, ".", res, chain, "2" if is_ligand else "1", str(pos),
                *[str(v) for v in coord], "1", "0", str(pos), chain, "1"]
        loop.add_row([gemmi.cif.quote(v) if v != "." else v for v in vals])
    doc.write_file(str(public / "predicted.cif"))
    save(public / "structure.json", structure)
    mol = Chem.MolFromSmiles(ligand["smiles"]); conf = Chem.Conformer(mol.GetNumAtoms())
    coords = {a["id"]: a["xyz"] for a in structure["ligand_atoms"]}
    for i, name in enumerate(ligand["atom_ids"]):
        conf.SetAtomPosition(i, coords[name]); mol.GetAtomWithIdx(i).SetProp("public_atom_id", name)
    mol.AddConformer(conf); mol.SetProp("atom_ids_in_order", json.dumps(ligand["atom_ids"]))
    writer = Chem.SDWriter(str(public / "ligand.sdf")); writer.write(mol); writer.close()
    # Evaluator files are never readable by the execution sandbox.
    save(private / "task.json", task)
    save(private / "baseline.json", original)
    import pose_contacts_protocol
    save(private / "provenance.json", {"source": str(source), "task_id": task_id,
         "source_task_sha256": digest(task_path), "fold_sha256": digest(folded),
         "scorer_sha256": digest(pose_contacts_protocol.__file__),
         "public_hashes": {p.name: digest(p) for p in sorted(public.iterdir())}})
    save(dest / "state.json", {"version": VERSION, "status": "active", "actions_used": 0,
         "max_actions": max_actions, "command_seconds": command_seconds})
    return dest
