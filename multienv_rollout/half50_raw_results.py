"""Export acquired raw assays and native tool-call receipts for inspection.

This offline report is never supplied to the policy. It adds original source
values alongside the exact values delivered through the environment.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import time
from pathlib import Path

from multienv.data import digest, load_primary, save
from .half50_protocol import SeparateBudgetEpisode


def text_value(value, unit, relation="="):
    return f"{'' if relation == '=' else relation}{value} {unit}".strip()


def export(out, project):
    data = json.loads((out / "environment.private.json").read_text())
    conf = json.loads((out / "configuration.json").read_text())
    roster = json.loads((project / "research/2026-11-26-secondary-endpoint-screen/roster.json").read_text())
    metadata = next(r for r in roster["environments"] if r["environment_id"] == data["environment_id"])
    original = load_primary(project, metadata)
    source_nodes = {n["id"]: n for n in original["nodes"]}
    ep = SeparateBudgetEpisode(data, seed=conf["seed"])
    goal = data["secondary_objectives"][0]["endpoint_id"]
    assays, calls, narrative = [], [], []

    def primary(node, decision, delivered):
        source = source_nodes[node]["measurement"]
        assert source.get("p_activity") == data_nodes[node]["measurement"].get("p_activity")
        row = dict(decision=decision, supplied_start=decision == 0, compound_id=ep.to_id[node], node_id=node,
            mode="potency", endpoint="IRAK4 IC50", endpoint_id="primary", raw_value=source.get("original_value"),
            raw_relation=source.get("relation"), raw_unit=source.get("original_unit"),
            raw_value_texts=[r.get("original_value_text") for r in source.get("source_records", [])],
            source_compound_id=source.get("source_compound_id"), source_measurement=source,
            delivered_measurement=delivered)
        assays.append(row)
        return text_value(row["raw_value"], row["raw_unit"], row["raw_relation"])

    data_nodes = {n["id"]: n for n in data["nodes"]}
    start = primary(ep.start_id, 0, ep.observation()["potency_history"][0]["potency"])
    narrative.append(f"Initial state: supplied compound #{ep.to_id[ep.start_id]}, IRAK4 IC50 {start}.")
    for path in sorted((out / "decisions").glob("decision-*/transition.json")):
        record = json.loads(path.read_text())
        response = ep.step(record["action"], request_id=f"decision-{record['decision']}", expected_revision=ep.revision)
        assert response == record["response"]
        decision = record["decision"] + 1
        action = record["action"]
        narrative.extend(["", f"Decision {decision} · {record['stage']}", json.dumps(action, ensure_ascii=False)])
        for attempt_dir in sorted(path.parent.glob("attempt-*")):
            receipt_path = attempt_dir / "response.json"
            if not receipt_path.exists():
                continue
            receipt = json.loads(receipt_path.read_text())
            calls.append(dict(decision=decision, attempt=int(attempt_dir.name.split("-")[-1]),
                accepted=attempt_dir.name == f"attempt-{record['attempt']}", native_tool_calls=receipt["calls"],
                response_receipt=receipt, response_receipt_path=str(receipt_path.resolve()),
                exact_input_path=str((attempt_dir / "request.json").resolve()),
                upstream_request_path=str((attempt_dir / "upstream-wire-request.json").resolve())))
        result = response["result"]
        if not result:
            continue
        node = ep.to_node[action["compound_id"]]
        if result["mode"] == "potency":
            value = primary(node, decision, result["measurement"])
            narrative.append(f"Revealed IRAK4 IC50: {value}; delivered {json.dumps(result['measurement'])}")
        else:
            key = result["endpoint_id"]
            endpoint = data["endpoints"][key]
            source = endpoint["measurements"][node]
            for raw, delivered in zip(source, result["measurements"], strict=True):
                assert raw["raw_value"] == delivered["raw_value"]
                assays.append(dict(decision=decision, supplied_start=False, compound_id=ep.to_id[node], node_id=node,
                    mode="secondary", endpoint=endpoint["name"], endpoint_id=key, raw_value=raw["raw_value"],
                    raw_relation=raw["relation"], raw_unit=raw["unit"], source_measurement=raw,
                    delivered_measurement=delivered))
            narrative.append(f"Revealed {endpoint['name']}: {json.dumps(result['measurements'], ensure_ascii=False)}")
    result_file = out / "result.json"
    result = json.loads(result_file.read_text()) if result_file.exists() else None
    summary = []
    for node in ep.measured:
        cid = ep.to_id[node]
        p = next(a for a in assays if a["mode"] == "potency" and a["compound_id"] == cid)
        secondary = [a for a in assays if a["mode"] == "secondary" and a["compound_id"] == cid]
        efflux = [a for a in secondary if a["endpoint_id"] == goal]
        summary.append(dict(compound_id=cid, supplied_start=p["supplied_start"], source_compound_id=p["source_compound_id"],
            potency_raw_value=p["raw_value"], potency_raw_relation=p["raw_relation"], potency_raw_unit=p["raw_unit"],
            p_activity=p["delivered_measurement"].get("p_activity"),
            efflux_raw_values=[a["raw_value"] for a in efflux], secondary_acquisitions=len({a["endpoint_id"] for a in secondary})))
    payload = dict(status="complete" if result else "running", model=conf["model"], effort=conf["effort"],
        environment_id=conf["environment_id"], assay_caps=data["assay_caps"],
        interpretation="Acquired measurements only. Original source values are included alongside exact environment-delivered records. Missing efflux in this report means not acquired. No hidden model reasoning is exported.",
        compound_summary=summary, assays=assays, accepted_decisions=len(narrative) and len(list((out / "decisions").glob("decision-*/transition.json"))),
        raw_native_tool_call_attempts=len(calls), run_result_path=str(result_file.resolve()) if result else None)
    save(out / "raw-assays.json", payload)
    (out / "raw-tool-calls.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in calls))
    (out / "raw-transcript.txt").write_text("\n".join(narrative) + "\n")
    fields = ["decision", "supplied_start", "compound_id", "node_id", "mode", "endpoint", "endpoint_id", "raw_value", "raw_relation", "raw_unit"]
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(assays)
    (out / "raw-assays.csv").write_text(stream.getvalue())
    lines = [f"# IRAK4 + efflux · Astra low · {'complete' if result else 'running'}", "",
        "Original source IC50 values and purchased efflux ratios. Lower is better for both numeric readouts. The model received pActivity for potency, where higher is better.", "",
        "| Compound | Source ID | IRAK4 IC50 (nM) | Efflux ratio |", "|---|---|---:|---:|"]
    for row in summary:
        value = text_value(row["potency_raw_value"], "", row["potency_raw_relation"])
        efflux = "; ".join(str(x) for x in row["efflux_raw_values"]) or "Not acquired"
        lines.append(f"| #{row['compound_id']}{' (start)' if row['supplied_start'] else ''} | {row['source_compound_id']} | {value} | {efflux} |")
    if result:
        i, f = result["initial_metrics"], result["final_metrics"]
        lines += ["", f"Joint recall: {i['joint_recall_percent']:.1f}% → {f['joint_recall_percent']:.1f}% ({result['joint_recall_change']:+.1f} percentage points); recovered {f['recovered_joint_compounds']}/{f['certified_joint_compounds']}.",
            f"Potency elite recall: {i['potency_elite_recall_percent']:.1f}% → {f['potency_elite_recall_percent']:.1f}% ({result['potency_elite_recall_change']:+.1f} percentage points); recovered {f['recovered_potency_elites']}/{f['potency_elite_count']}.",
            f"Measurements: {f['potency_measurements_including_start']}/{conf['potency_cap']} potency including start; {f['endpoint_measurements']}/{conf['secondary_cap']} secondary.",
            f"Ending: {f['termination_reason']}."]
    lines += ["", f"[Raw assay records]({out / 'raw-assays.json'}) · [Native tool-call receipts]({out / 'raw-tool-calls.jsonl'}) · [Full decision transcript]({out / 'raw-transcript.txt'})"]
    (out / "RAW_RESULTS.md").write_text("\n".join(lines) + "\n")
    save(out / "raw-export-validation.json", dict(status="PASS", transitions_replayed=True,
        original_primary_source_hash_verified=True, acquired_compounds=len(summary),
        potency_assays=sum(a["mode"] == "potency" for a in assays),
        endpoint_assays=len(ep.secondary_measured), raw_observation_rows=len(assays),
        hidden_model_reasoning_exported=False, exporter_sha256=digest(__file__), completed=result is not None))
    return bool(result)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--project", type=Path, required=True)
    p.add_argument("--watch", action="store_true")
    args = p.parse_args()
    while True:
        done = export(args.run.resolve(), args.project.resolve())
        if done or not args.watch:
            print(json.dumps(dict(status="complete" if done else "updated", report=str(args.run / "RAW_RESULTS.md"))))
            return
        time.sleep(3)


if __name__ == "__main__":
    main()
