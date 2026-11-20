"""Public, stdlib-only geometry helpers. Distances are in Angstrom."""
import argparse
import json
import math
import os
from pathlib import Path


def distances(structure):
    groups = {}
    for atom in structure["protein_atoms"]:
        groups.setdefault(atom["residue_group"], []).append(atom["xyz"])
    for ligand in structure["ligand_atoms"]:
        for group, points in sorted(groups.items()):
            yield {"atom": ligand["id"], "residue_group": group,
                   "distance": min(math.dist(ligand["xyz"], p) for p in points)}


def contacts(structure, cutoff=5.0):
    return {"interactions": [dict(c, distance=round(c["distance"], 2))
                             for c in distances(structure) if c["distance"] <= cutoff]}


def pocket(structure, radius=10.0):
    residues = {}
    for c in distances(structure):
        residue = c["residue_group"].rsplit(":", 1)[0]
        residues[residue] = min(residues.get(residue, math.inf), c["distance"])
    return [{"residue": r, "minimum_distance": round(d, 3)}
            for r, d in sorted(residues.items()) if d <= radius]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["contacts", "pocket", "distance"])
    p.add_argument("--structure", type=Path,
                   default=Path(os.environ.get("POCKET_INPUT", ".")) / "structure.json")
    p.add_argument("--radius", type=float, default=10)
    p.add_argument("--cutoff", type=float, default=5)
    p.add_argument("--atom"); p.add_argument("--group")
    a = p.parse_args(); structure = json.loads(a.structure.read_text())
    if a.command == "contacts": result = contacts(structure, a.cutoff)
    elif a.command == "pocket": result = pocket(structure, a.radius)
    else:
        result = [c for c in distances(structure)
                  if c["atom"] == a.atom and c["residue_group"] == a.group]
        if not result: p.error("Unknown atom/group; inspect structure.json for identifiers")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__": main()
