"""Post-run audit of actual upstream requests, state replay, and independent ranks."""
import argparse
import json
import math
from pathlib import Path

from multienv.data import digest, fingerprint, save
from . import half50_protocol as protocol
from .run import check_sources


def certified(intervals, direction):
    oriented = {}
    for node, (lo, hi) in intervals.items():
        oriented[node] = (lo, hi) if direction == "higher" else (-hi, -lo)
    k = math.ceil(len(intervals)/10)
    return {node for node, (lo, _) in oriented.items()
            if sum(upper > lo for other, (_, upper) in oriented.items() if other != node) < k}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    out = p.parse_args().run
    check_sources(out)
    data = json.loads((out / "environment.private.json").read_text())
    config = json.loads((out / "configuration.json").read_text())
    result = json.loads((out / "result.json").read_text())
    ep = protocol.SeparateBudgetEpisode(data, seed=config["seed"])
    thread_ids, requests = set(), 0
    for path in sorted((out / "decisions").glob("decision-*/transition.json")):
        record = json.loads(path.read_text())
        before = ep.observation()
        for directory in sorted(path.parent.glob("attempt-*")):
            public = json.loads((directory / "public.json").read_text())
            state_public = {k:v for k,v in public.items() if k != "correction_feedback"}
            assert state_public == before
            original = json.loads((directory / "sdk-wire-request.json").read_text())
            wire = json.loads((directory / "upstream-wire-request.json").read_text())
            receipt = json.loads((directory / "forwarding-receipt.json").read_text())
            response = json.loads((directory / "response.json").read_text())
            validation = json.loads((directory / "cache-validation.json").read_text())
            for field, file in (("sdk_request_sha256", "sdk-wire-request.json"), ("upstream_request_sha256", "upstream-wire-request.json")):
                assert digest(directory / file) == receipt[field]
            assert digest(directory / "upstream-response.sse") == validation["upstream_response_sha256"]
            assert digest(directory / "rollout.jsonl") == response["rollout_sha256"]
            assert digest(directory / "events.jsonl") == response["events_sha256"]
            assert wire == protocol.transform(original, public, config["model"], config["effort"])
            assert wire["model"] == "gpt-6-astra" and wire["reasoning"]["effort"] == "low"
            # Independently reconstruct EVERY public field from the actual wire.
            messages = [x for x in wire["input"] if x.get("type") == "message"]
            prefixes = ["# Multienv task and assay catalog\n",
                        "\n\nAcquired measurements and saved decision sentences:\n",
                        "\n\nCurrent stage and state:\n"]
            assert len(messages) == 4 and messages[0]["content"][0]["text"] == protocol.SYSTEM
            reconstructed = {}
            for item, prefix in zip(messages[1:], prefixes):
                text = item["content"][0]["text"]
                assert text.startswith(prefix)
                fields = json.loads(text[len(prefix):])
                assert not reconstructed.keys() & fields.keys()
                reconstructed.update(fields)
            assert reconstructed == public
            assert not wire.get("previous_response_id")
            assert all(item.get("type") not in ("reasoning", "function_call", "function_call_output") for item in wire["input"])
            assert response["thread_id"] not in thread_ids
            thread_ids.add(response["thread_id"])
            requests += 1
            if directory.name == f"attempt-{record['attempt']}":
                assert protocol.decode_calls(response["calls"]) == record["action"]
        replay = ep.step(record["action"], request_id=f"decision-{record['decision']}", expected_revision=ep.revision)
        assert replay == record["response"]
        assert len(ep.measured) <= config["potency_cap"] and len(ep.secondary_measured) <= config["secondary_cap"]
    assert fingerprint(ep.state()) == result["final_state_sha256"]
    assert ep.evaluate() == result["final_metrics"]
    primary = {}
    for n in data["nodes"]:
        m = n["measurement"]
        primary[n["id"]] = (m["p_activity"], m["p_activity"]) if m.get("p_activity") is not None else (
            m["p_activity_lower"] if m.get("p_activity_lower") is not None else -math.inf,
            m["p_activity_upper"] if m.get("p_activity_upper") is not None else math.inf)
    joint = certified(primary, "higher")
    for objective in data["secondary_objectives"]:
        intervals = {}
        for node, records in data["endpoints"][objective["endpoint_id"]]["measurements"].items():
            low, high = -math.inf, math.inf
            for record in records:
                m = record.get("canonical_numeric")
                if not m:
                    continue
                if m["relation"] == "=":low, high = max(low,m["value"]), min(high,m["value"])
                if m["relation"].startswith(">"):low=max(low,m["value"])
                if m["relation"].startswith("<"):high=min(high,m["value"])
            if low <= high and (math.isfinite(low) or math.isfinite(high)):
                intervals[node]=(low,high)
        joint &= certified(intervals, objective["direction"])
    recovered = {n for n in joint & set(ep.measured)
                 if all((n,o["endpoint_id"]) in set(ep.secondary_measured) for o in data["secondary_objectives"])}
    assert joint == ep.joint and len(recovered) == result["final_metrics"]["recovered_joint_compounds"]
    assert ep.terminal is not None and result["status"] == "complete"
    if recovered:
        assert ep.terminal == "joint_qualifier_recovered"
        assert record["action"]["action"] == "assay_endpoint"
        assert record["response"]["observation"]["terminated"]
    assert all("floor(0.50*N)" in json.loads(p.read_text())["task"]
               for p in (out / "decisions").glob("decision-*/observation.json"))
    report = dict(status="PASS", upstream_requests=requests, unique_sdk_threads=len(thread_ids),
        accepted_decisions=result["decisions"], wire_public_fields_reconstructed=True,
        inherited_instructions=0, replayed_prior_reasoning=0, live_model="gpt-6-astra", live_effort="low",
        all_evidence_hashes_verified=True, transitions_replayed=True, separate_caps_respected=True,
        independent_quadratic_rank_check=True, independent_joint_population=len(joint), independent_joint_recovered=len(recovered),
        automatic_first_joint_termination=True, checker_sha256=digest(__file__))
    save(out / "post-run-audit.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
