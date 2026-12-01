"""Build a curator viewer from immutable, completed rollout evidence."""
import argparse
import json
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--project", type=Path, required=True)
    p.add_argument("--site", type=Path, required=True)
    args = p.parse_args()
    project, site = args.project.resolve(), args.site.resolve()
    sys.path.insert(0, str(project / "medchem-rl"))
    from multienv.data import digest, fingerprint, load_primary
    from multienv_rollout.protocol import SeparateBudgetEpisode as OriginalEpisode
    from multienv_rollout.half50_protocol import SeparateBudgetEpisode as HalfEpisode
    from multienv_rollout.run import check_sources
    from rdkit import Chem
    from rdkit.Chem.Draw import rdMolDraw2D

    roster = json.loads((project / "research/2026-11-26-secondary-endpoint-screen/roster.json").read_text())
    roster = {r["environment_id"]: r for r in roster["environments"]}
    specs = [
        dict(id="irak4-50", label="IRAK4 · efflux · 50% caps", target="IRAK4", percent=50,
             directory="multienv-astra-low-20261201-irak4-efflux-50pct", secondary="Efflux ratio", secondary_unit="ratio"),
        dict(id="irak4-10", label="IRAK4 · efflux · 10% caps", target="IRAK4", percent=10,
             directory="multienv-astra-low-20261130-irak4-efflux", secondary="Efflux ratio", secondary_unit="ratio"),
        dict(id="menin-10", label="Menin · cellular IC50 · 10% caps", target="Menin", percent=10,
             directory="multienv-astra-light-20261130-menin-v2", secondary="Cellular IC50", secondary_unit="nM"),
    ]
    reports, registry = [], []
    for spec in specs:
        run = project / "output" / spec["directory"]
        check_sources(run)
        conf = json.loads((run / "configuration.json").read_text())
        env = json.loads((run / "environment.private.json").read_text())
        result = json.loads((run / "result.json").read_text())
        assert result["status"] == "complete"
        cls = HalfEpisode if spec["percent"] == 50 else OriginalEpisode
        ep = cls(env, seed=conf["seed"])
        original = load_primary(project, roster[env["environment_id"]])
        source = {n["id"]: n for n in original["nodes"]}
        folder = site / "runs" / spec["id"]
        (folder / "molecules").mkdir(parents=True, exist_ok=True)
        (folder / "inputs").mkdir(exist_ok=True)
        (folder / "calls").mkdir(exist_ok=True)
        base_url = f"runs/{spec['id']}/"
        goal = env["secondary_objectives"][0]["endpoint_id"]
        nodes = []
        for n, cid in sorted(ep.to_id.items(), key=lambda x: x[1]):
            image = folder / "molecules" / f"compound-{cid}.svg"
            if not image.exists():
                mol = Chem.MolFromSmiles(ep.nodes[n]["smiles"])
                assert mol is not None
                draw = rdMolDraw2D.MolDraw2DSVG(440, 260)
                draw.drawOptions().clearBackground = False
                rdMolDraw2D.PrepareAndDrawMolecule(draw, mol)
                draw.FinishDrawing()
                image.write_text(draw.GetDrawingText())
            m = source[n]["measurement"]
            raw = dict(value=m.get("original_value"), unit=m.get("original_unit"), relation=m.get("relation", "="),
                       text=[r.get("original_value_text") for r in m.get("source_records", [])])
            nodes.append(dict(compound_id=cid, node_id=n, smiles=ep.nodes[n]["smiles"],
                image=base_url + f"molecules/compound-{cid}.svg", potency=ep.nodes[n]["measurement"], potency_raw=raw,
                secondary={k: ep._secondary_result(n, k) for k, e in ep.endpoints.items() if n in e["measurements"]},
                joint=n in ep.joint))

        def compact_observation(o):
            keep = {k: v for k, v in o.items() if k in ("stage", "revision", "assay_caps", "potency_assays_used_including_start",
                "endpoint_assays_used", "terminated", "termination_reason", "potency_history", "endpoint_history")}
            keep["potency_history"] = [dict(compound_id=r["compound_id"], potency=r["potency"]) for r in o["potency_history"]]
            return keep

        def score():
            e = ep.evaluate()
            return {k: e[k] for k in ("recovered_joint_compounds", "certified_joint_compounds", "joint_recall_percent",
                "potency_elite_recall_percent", "potency_elite_count", "recovered_potency_elites")}

        def raw_primary(cid, decision):
            m = source[ep.to_node[cid]]["measurement"]
            values = [r.get("original_value_text") for r in m.get("source_records", []) if r.get("original_value_text")]
            value = "; ".join(dict.fromkeys(values)) or str(m.get("original_value", ""))
            return dict(decision=decision, compound_id=cid, endpoint_id="primary", name=spec["target"] + " " + m.get("endpoint", "potency"),
                        value=value, unit=m.get("original_unit", ""), scored=True)

        initial = ep.observation()
        (folder / "inputs" / "initial.txt").write_text(json.dumps(initial, indent=2, ensure_ascii=False) + "\n")
        steps = [dict(index=0, action=None, observation=compact_observation(initial), evaluation=score(), corrections=[],
                      input_url=base_url + "inputs/initial.txt")]
        assays = [raw_primary(ep.to_id[ep.start_id], 0)]
        native_calls = []
        for path in sorted((run / "decisions").glob("decision-*/transition.json")):
            record = json.loads(path.read_text())
            replay = ep.step(record["action"], request_id=f"decision-{record['decision']}", expected_revision=ep.revision)
            assert replay == record["response"], "Viewer replay differs from committed evidence"
            attempt = path.parent / f"attempt-{record['attempt']}"
            public = json.loads((attempt / "public.json").read_text())
            request = json.loads((attempt / "request.json").read_text())
            receipt = json.loads((attempt / "response.json").read_text())
            number = record["decision"] + 1
            (folder / "inputs" / f"{number}.txt").write_text(request["input_text"])
            shutil.copyfile(attempt / "response.json", folder / "calls" / f"{number}.json")
            native_calls.append(dict(decision=number, **receipt))
            before = {k: v for k, v in public.items() if k in ("stage", "available_modes", "branch_options", "available_choices", "selected_branch")}
            corrections = [json.loads(p.read_text()) for p in sorted(path.parent.glob("attempt-*/rejection.json"))]
            steps.append(dict(index=number, action=record["action"], stage=record["stage"], observation=compact_observation(replay["observation"]),
                input=before, input_url=base_url + f"inputs/{number}.txt", call_url=base_url + f"calls/{number}.json",
                result=replay["result"], assay_cost=replay["assay_cost"], evaluation=score(), corrections=corrections))
            a, outcome = record["action"], replay["result"]
            if outcome:
                if outcome["mode"] == "potency":
                    assays.append(raw_primary(a["compound_id"], number))
                else:
                    for m in outcome["measurements"]:
                        assays.append(dict(decision=number, compound_id=a["compound_id"], endpoint_id=a["endpoint_id"],
                            name=ep.endpoints[a["endpoint_id"]]["name"], value=m["raw_value"], unit=m["reported_unit"], scored=a["endpoint_id"] == goal))
        assert ep.evaluate() == result["final_metrics"]
        objective = dict(endpoint_id=goal, **{k: ep.endpoints[goal][k] for k in ("name", "target", "unit", "conditions")},
                         direction=env["secondary_objectives"][0]["direction"])
        secondary_counts = Counter(ep.endpoints[k]["name"] for _, k in ep.secondary_measured)
        private = dict(joint_compounds=[ep.to_id[n] for n in sorted(ep.joint)],
            potency_cutoff=ep.primary_rank["cutoff"], secondary_cutoff=ep.secondary_ranks[goal]["cutoff"])
        private["offers"] = {str(cid): [s["index"] for s in steps if s.get("input", {}).get("stage") == "potency_selection"
            and any(c["compound_id"] == cid for c in s["input"]["available_choices"])] for cid in private["joint_compounds"]}
        payload = dict(title=spec["target"] + " · " + spec["secondary"],
            meta={k: v for k, v in spec.items() if k != "directory"},
            config={k: conf[k] for k in ("protocol", "model", "effort", "target", "compounds", "endpoint_recorded_compounds", "potency_cap", "secondary_cap")},
            catalog=initial["endpoint_catalog"], nodes=nodes, goal_endpoint_id=goal, goal=objective, steps=steps,
            result={k: result[k] for k in ("status", "decisions", "joint_recall_change", "potency_elite_recall_change")},
            initial_metrics=steps[0]["evaluation"], final_metrics=steps[-1]["evaluation"],
            ending=ep.terminal, secondary_counts=dict(secondary_counts), raw_assays=assays, evaluator=private,
            environment_fingerprint=fingerprint(env), disclosure="Owner-private curator viewer. Unpurchased labels stay hidden by default. This site is never supplied to the model.")
        (folder / "data.json").write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")
        (folder / "native-calls.jsonl").write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in native_calls))
        for file in ("raw-assays.json", "raw-assays.csv", "raw-transcript.txt", "REPORT.txt"):
            if (run / file).exists():
                shutil.copyfile(run / file, folder / file)
        command = [sys.executable, str(Path(__file__).with_name("export-graph.py")), "--environment", str(run / "environment.private.json"),
                   "--trajectory", str(folder / "data.json"), "--output", str(folder / "graph.json")]
        graph_result = subprocess.run(command, check=True, capture_output=True, text=True)
        report = dict(id=spec["id"], decisions=len(steps)-1, compounds=len(nodes), transitions_replayed=True,
            source_hashes_verified=True, final_score_matches=True, graph=json.loads(graph_result.stdout),
            max_input_bytes=max(p.stat().st_size for p in (folder / "inputs").glob("*.txt")),
            data_bytes=(folder / "data.json").stat().st_size, credentials_exported=False, hidden_model_reasoning_exported=False)
        reports.append(report)
        registry.append(dict(id=spec["id"], label=spec["label"], data=base_url+"data.json", graph=base_url+"graph.json", base=base_url,
                             downloads=[f for f in ("raw-assays.csv", "raw-assays.json", "native-calls.jsonl", "raw-transcript.txt", "REPORT.txt") if (folder / f).exists()]))
    (site / "runs.json").write_text(json.dumps(dict(default="irak4-50", runs=registry), indent=2) + "\n")
    (site.parent / "viewer-export-validation.json").write_text(json.dumps(dict(status="PASS", runs=reports, exporter_sha256=digest(__file__)), indent=2) + "\n")
    print(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()
