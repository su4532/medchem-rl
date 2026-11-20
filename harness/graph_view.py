"""Operator-only layouts of existing graphs and recorded model trajectories.

No edges are inferred or rebuilt. No new pool admission takes place. This module
is used only by the results server, never by the model/controller input path.
"""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
CACHE = HERE / "graph-layouts-v1"


def layout_path(entry):
    return CACHE / (entry["sha256"] + ".json")


def prepare(entry):
    output = layout_path(entry)
    if output.exists():
        return json.loads(output.read_text())
    import networkx as nx
    source = Path(entry["path"]).read_bytes()
    if hashlib.sha256(source).hexdigest() != entry["sha256"]:
        raise ValueError("Graph source differs from the pinned environment")
    environment = json.loads(source)
    nodes = sorted(environment["nodes"], key=lambda n: n["id"])
    indices = {node["id"]: i for i, node in enumerate(nodes)}
    edges = sorted({tuple(sorted((indices[e["source"]], indices[e["target"]]))) for e in environment["edges"]})
    graph = nx.Graph()
    graph.add_nodes_from(range(len(nodes)))
    graph.add_edges_from(edges)
    positions = nx.spring_layout(graph, seed=23, iterations=65, method="energy", gravity=1.0)
    result = {"environment_sha256": entry["sha256"], "environment_id": environment["environment_id"],
              "layout": "NetworkX spring energy layout, seed 23; positions use edges only, not activity labels.",
              "node_count": len(nodes), "edge_count": len(edges), "components": nx.number_connected_components(graph),
              "nodes": [{"index": i, "x": round(float(positions[i][0]), 6),
                         "y": round(float(positions[i][1]), 6), "smiles": node["smiles"]}
                        for i, node in enumerate(nodes)], "edges": edges}
    CACHE.mkdir(exist_ok=True)
    temp = output.with_suffix(".tmp")
    temp.write_text(json.dumps(result, separators=(",", ":")) + "\n")
    temp.replace(output)
    return result


@lru_cache(maxsize=16)
def saved_layout(manifest_path, name):
    manifest = json.loads(Path(manifest_path).read_text())
    entry = manifest["environments"][name]
    result = json.loads(layout_path(entry).read_text())
    if result["environment_sha256"] != entry["sha256"]:
        raise ValueError("Layout is stale")
    return result


def graph_payload(config, name, observations):
    layout = saved_layout(config["manifest"], name)
    by_smiles = {n["smiles"]: n["index"] for n in layout["nodes"]}
    edges = {tuple(edge) for edge in layout["edges"]}
    frames, acquisitions = [], []
    for obs in observations:
        public_ids = {m["id"]: by_smiles[m["smiles"]] for m in obs["observed"] + obs["candidates"]}
        frame = {"query": obs["query_count"], "best": obs.get("best_p_activity"),
            "observed": [{"node": public_ids[m["id"]], "id": m["id"], "measurement": m.get("measurement")}
                         for m in obs["observed"]],
            "candidates": [{"node": public_ids[m["id"]], "parent": public_ids[m["parent_id"]],
                            "id": m["id"], "edit": m["edit"]} for m in obs["candidates"]]}
        if frames and obs["query_count"] > frames[-1]["query"]:
            acquired = frame["observed"][-1]
            witness = next(c for c in frames[-1]["candidates"] if c["node"] == acquired["node"])
            pair = tuple(sorted((witness["parent"], acquired["node"])))
            if pair not in edges:
                raise ValueError("Recorded acquisition is not an edge in the stored graph")
            acquisitions.append({"query": frame["query"], "node": acquired["node"],
                "parent": witness["parent"], "previous": frames[-1]["observed"][-1]["node"],
                "edit": witness["edit"]})
        frames.append(frame)
    return {**layout, "frames": frames, "acquisitions": acquisitions,
            "scope": "Operator view of the existing full graph. The model received only recorded menus and observations."}


@lru_cache(maxsize=256)
def structure_svg(manifest_path, name, node_index):
    layout = saved_layout(manifest_path, name)
    if not 0 <= node_index < len(layout["nodes"]):
        raise ValueError("Unknown graph node")
    from rdkit import Chem
    from rdkit.Chem.Draw import rdMolDraw2D
    molecule = Chem.MolFromSmiles(layout["nodes"][node_index]["smiles"])
    if molecule is None:
        raise ValueError("Structure cannot be depicted")
    drawer = rdMolDraw2D.MolDraw2DSVG(330, 190)
    rdMolDraw2D.PrepareAndDrawMolecule(drawer, molecule)
    drawer.FinishDrawing()
    return drawer.GetDrawingText().encode()


if __name__ == "__main__":
    manifest = json.loads((HERE / "panel-v3.private.json").read_text())
    for name, entry in manifest["environments"].items():
        result = prepare(entry)
        print(json.dumps({"environment": name, "nodes": result["node_count"], "edges": result["edge_count"]}), flush=True)
