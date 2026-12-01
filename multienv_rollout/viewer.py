"""Export a curator-only trajectory view, never an input to the policy."""
import argparse
import json
import time
from pathlib import Path

from multienv.data import fingerprint, save
from .protocol import SeparateBudgetEpisode


def export(run, site):
    from rdkit import Chem
    from rdkit.Chem.Draw import rdMolDraw2D
    run, site = Path(run), Path(site)
    data = json.loads((run / "environment.private.json").read_text())
    config = json.loads((run / "configuration.json").read_text())
    ep = SeparateBudgetEpisode(data, seed=config["seed"])
    (site / "molecules").mkdir(parents=True, exist_ok=True)
    nodes = []
    for node, cid in sorted(ep.to_id.items(), key=lambda pair: pair[1]):
        file = site / "molecules" / f"compound-{cid}.svg"
        if not file.exists():
            mol = Chem.MolFromSmiles(ep.nodes[node]["smiles"])
            if mol is None:
                raise ValueError("Source structure cannot be drawn")
            drawer = rdMolDraw2D.MolDraw2DSVG(440, 260)
            drawer.drawOptions().clearBackground = False
            rdMolDraw2D.PrepareAndDrawMolecule(drawer, mol)
            drawer.FinishDrawing()
            file.write_text(drawer.GetDrawingText())
        node_data = dict(compound_id=cid, node_id=node, smiles=ep.nodes[node]["smiles"], image=f"molecules/compound-{cid}.svg",
            potency=ep.nodes[node]["measurement"], secondary={})
        for key, endpoint in ep.endpoints.items():
            if node in endpoint["measurements"]:
                node_data["secondary"][key] = ep._secondary_result(node, key)
        nodes.append(node_data)
    steps = [dict(index=0, action=None, observation=ep.observation(), evaluation=ep.evaluate(), corrections=[])]
    for path in sorted((run / "decisions").glob("decision-*/transition.json")):
        record = json.loads(path.read_text())
        before = ep.observation()
        response = ep.step(record["action"], request_id=f"decision-{record['decision']}", expected_revision=ep.revision)
        if response != record["response"]:
            raise RuntimeError("Viewer transition replay differs from committed evidence")
        directory = path.parent / f"attempt-{record['attempt']}"
        actual_input = json.loads((directory / "public.json").read_text())
        request = json.loads((directory / "request.json").read_text())
        corrections = [json.loads(p.read_text()) for p in sorted(path.parent.glob("attempt-*/rejection.json"))]
        steps.append(dict(index=len(steps), action=record["action"], stage=record["stage"],
            observation=response["observation"], result=response["result"], assay_cost=response["assay_cost"],
            input=actual_input, input_text=request["input_text"], evaluation=ep.evaluate(), corrections=corrections,
            thread_id=record["thread_id"]))
    result_path = run / "result.json"
    result = json.loads(result_path.read_text()) if result_path.exists() else None
    progress = json.loads((run / "progress.json").read_text())
    payload = dict(title="Menin · Astra trajectory", config={k:v for k,v in config.items() if k not in ("start_id",)},
        nodes=nodes, goal_endpoint_id=data["secondary_objectives"][0]["endpoint_id"],
        steps=steps, result=result, progress=progress,
        disclosure="Curator view. Unpurchased labels exist in this export but stay hidden in the default interface. This site was never supplied to the rollout model.",
        updated_unix=time.time(), environment_fingerprint=fingerprint(data))
    save(site / "data.json", payload)
    save(run / "viewer-export-validation.json", dict(status="PASS", steps=len(steps), compounds=len(nodes),
        all_transitions_replayed=True, hidden_model_reasoning_exported=False, credentials_exported=False,
        completed=result is not None, environment_fingerprint=fingerprint(data)))
    return bool(result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--site", type=Path, required=True)
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    while True:
        complete = export(args.run, args.site)
        if complete or not args.watch:
            print(json.dumps(dict(status="complete" if complete else "updated", site=str(args.site))))
            return
        time.sleep(3)


if __name__ == "__main__":
    main()
