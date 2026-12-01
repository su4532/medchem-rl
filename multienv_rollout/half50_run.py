"""Run one explicitly selected environment using the frozen multienv policy.

This entry point leaves the Menin runner and completed experiment unchanged.
This run uses separate fifty-percent caps and evaluator termination on the first recovered joint qualifier.
"""
from __future__ import annotations

import argparse
import asyncio
import copy
import fcntl
import importlib.metadata
import json
import time
from pathlib import Path

from multienv.data import digest, fingerprint, save
from . import half50_protocol as protocol
from . import half50_sdk as sdk
from multienv.environment import InvalidAction
from . import run as base


def prepare(out, environment, selection):
    out.mkdir(parents=True, exist_ok=True)
    if (out / "configuration.json").exists():
        base.check_sources(out)
        conf = json.loads((out / "configuration.json").read_text())
        if digest(environment) != conf["parent_environment_sha256"] or digest(selection) != conf["parent_selection_sha256"]:
            raise RuntimeError("Selected parent artifacts changed")
        return conf
    parent = json.loads(selection.read_text())
    data = json.loads(environment.read_text())
    if fingerprint(data) != parent["environment_fingerprint"]:
        raise ValueError("Selected environment does not match its curation record")
    cap = len(data["nodes"]) // 2
    data["assay_caps"] = dict(potency=cap, endpoint=cap)
    data["total_budget"] = 2 * cap
    data["rollout_protocol"] = protocol.VERSION
    if data["assay_caps"] != dict(potency=cap, endpoint=cap) or data["total_budget"] != 2 * cap:
        raise ValueError("Expected separate fifty-percent caps with no transfer")
    ep = protocol.SeparateBudgetEpisode(data)
    if not ep.joint:
        raise ValueError("This demonstration requires a certified joint qualifier")
    goal = data["endpoints"][data["secondary_objectives"][0]["endpoint_id"]]
    sdk.prepare_runtime(out / "runtime")
    save(out / "environment.private.json", data)
    conf = dict(protocol=protocol.VERSION, runner="selected-half50-until-joint-v1",
        model=protocol.MODEL, effort=protocol.EFFORT, user_label="Astra low",
        sdk_version=importlib.metadata.version("openai-codex"),
        environment_id=data["environment_id"], target=parent["target"], compounds=len(data["nodes"]),
        endpoint_recorded_compounds=len(goal["measurements"]), confirmed_joint_qualifiers=len(ep.joint),
        start_id=data["start_id"], seed=0, selection=parent["selection"],
        secondary_endpoint=goal["name"], secondary_direction=data["secondary_objectives"][0]["direction"],
        potency_cap=cap, secondary_cap=cap,
        termination="Automatic first certified joint recovery; no voluntary early stop; assay caps/no-available-assays end otherwise.",
        budget="Separate floor(0.50*N) caps for potency and secondary compound-endpoint assays; both use full N; starting potency counts against its cap; no transfer.",
        model_call_boundary="Fresh persistent official-SDK thread per stage/attempt; observed ledger plus accepted short decision sentences only.",
        invalid_actions="No charge; up to two corrections per stage, then protocol failure; raw attempts retained.",
        infrastructure="Preserve and halt on incomplete attempt; no blind retry and no failure-zero imputation.",
        environment_fingerprint=fingerprint(data), parent_environment=str(environment),
        parent_environment_sha256=digest(environment), parent_selection=str(selection),
        parent_selection_sha256=digest(selection), calls_authorized="One rollout; offline wire audit has zero live inference.")
    save(out / "configuration.json", conf)
    hashes = base.sources()
    for path in (Path(__file__), Path(protocol.__file__), Path(sdk.__file__),
                 Path(__file__).with_name("half50_raw_results.py"), Path(__file__).with_name("half50_audit_run.py"),
                 sdk.HARNESS / "gap95_sdk.py", sdk.HARNESS / "elite8_codex.py"):
        hashes[str(path.resolve())] = digest(path)
    save(out / "source-hashes.json", hashes)
    save(out / "initial-observation.json", ep.observation())
    save(out / "progress.json", dict(status="prepared", decisions=0, potency_used=1, secondary_used=0,
        potency_cap=cap, secondary_cap=cap))
    return conf


async def audit(out):
    sdk.require_isolation()
    base.check_sources(out)
    conf = json.loads((out / "configuration.json").read_text())
    target = out / "offline-audit"
    if (target / "audit.json").exists():
        return json.loads((target / "audit.json").read_text())
    data = json.loads((out / "environment.private.json").read_text())
    key = data["secondary_objectives"][0]["endpoint_id"]
    data["start_id"] = sorted(data["endpoints"][key]["measurements"])[0]
    ep = protocol.SeparateBudgetEpisode(data)
    states = [ep.observation()]
    ep.step(dict(action="choose_mode", mode="potency", rationale="Explore the graph."))
    states.append(ep.observation())
    name, args = base.example_action(ep.observation())
    ep.step(dict(action=name, **args))
    states.append(ep.observation())
    other = protocol.SeparateBudgetEpisode(data)
    other.step(dict(action="choose_mode", mode="endpoint", rationale="Inspect a secondary endpoint."))
    states.append(other.observation())
    reports = []
    for i, public in enumerate(states):
        directory = target / f"case-{i:02d}-{public['stage']}"
        save(directory / "public.json", public)
        response = await sdk.call(out / "runtime", directory, public, conf["model"], effort=conf["effort"],
                                  timeout=60, _mock=base.mock_response)
        original = json.loads((directory / "sdk-wire-request.json").read_text())
        wire = json.loads((directory / "upstream-wire-request.json").read_text())
        assert wire == protocol.transform(original, public, conf["model"], conf["effort"])
        messages = [x for x in wire["input"] if x.get("type") == "message"]
        assert "".join(x["content"][0]["text"] for x in messages[1:]) == protocol.render_input(public)
        assert all(s not in json.dumps(wire) for s in ("AGENTS.md", "OFFLINE_PRIVATE_REASONING_CANARY", "certified_joint_node_ids"))
        assert await sdk.call(out / "runtime", directory, public, conf["model"], effort=conf["effort"],
                              timeout=60, _mock=base.mock_response) == response
        protocol.decode_calls(response["calls"])
        for change in ("model", "effort", "continuation", "reasoning", "instructions", "tools"):
            bad = copy.deepcopy(original)
            if change == "model":
                bad["model"] = "incorrect-model"
            elif change == "effort":
                bad["reasoning"]["effort"] = "high"
            elif change == "continuation":
                bad["previous_response_id"] = "previous"
            elif change == "reasoning":
                bad["input"].append(dict(type="reasoning", encrypted_content="PRIVATE"))
            elif change == "tools":
                bad["tools"] = [dict(name="shell")]
            else:
                next(x for x in bad["input"] if x.get("type") == "message" and x.get("role") == "developer")["content"][0]["text"] += " AGENTS"
            try:
                protocol.transform(bad, public, conf["model"], conf["effort"])
            except ValueError:
                pass
            else:
                raise AssertionError(change)
        reports.append(dict(stage=public["stage"], thread_id=response["thread_id"], effort=wire["reasoning"]["effort"]))
    assert len({r["thread_id"] for r in reports}) == 4
    base.check_sources(out)
    report = dict(status="PASS", live_inference_calls=0, official_sdk_generations=4, stages=reports,
        checks=["Actual SDK model and low effort", "All stage-native tools", "Fresh persistent isolated threads",
                "No inherited instructions or prior reasoning", "Exact public content", "Receipt replay without extra requests",
                "24 adversarial wire mutations rejected"], configuration_sha256=digest(out / "configuration.json"))
    save(target / "audit.json", report)
    print(json.dumps(report), flush=True)
    return report


async def rollout(out):
    sdk.require_isolation()
    base.check_sources(out)
    conf = json.loads((out / "configuration.json").read_text())
    audit_report = json.loads((out / "offline-audit/audit.json").read_text())
    if audit_report["status"] != "PASS" or audit_report["live_inference_calls"] != 0:
        raise RuntimeError("Offline wire audit required")
    if (out / "result.json").exists():
        return json.loads((out / "result.json").read_text())
    base.immutable(out / "isolation.json", dict(codex_home=str(sdk.require_isolation()), inherited_instructions=False))
    data = json.loads((out / "environment.private.json").read_text())
    if fingerprint(data) != conf["environment_fingerprint"]:
        raise RuntimeError("Derived run environment changed")
    ep = protocol.SeparateBudgetEpisode(data, seed=conf["seed"])
    initial = ep.evaluate()
    accepted, failure = [], None
    began = time.time()
    for decision in range(3 * conf["potency_cap"] + 2 * conf["secondary_cap"] + 1):
        if ep.terminal:
            break
        directory = out / "decisions" / f"decision-{decision:03d}"
        public = ep.observation()
        base.immutable(directory / "observation.json", public)
        transition = directory / "transition.json"
        if transition.exists():
            record = json.loads(transition.read_text())
            response = ep.step(record["action"], request_id=f"decision-{decision}", expected_revision=ep.revision)
            if response != record["response"]:
                raise RuntimeError("Accepted transition replay differs")
            accepted.append(record)
            continue
        feedback = []
        for attempt in range(3):
            request_public = copy.deepcopy(public)
            if feedback:
                request_public["correction_feedback"] = copy.deepcopy(feedback)
            attempt_dir = directory / f"attempt-{attempt}"
            base.immutable(attempt_dir / "public.json", request_public)
            response = await sdk.call(out / "runtime", attempt_dir, request_public, conf["model"],
                                      effort=conf["effort"], timeout=1850)
            try:
                action = protocol.decode_calls(response["calls"])
                result = ep.step(action, request_id=f"decision-{decision}", expected_revision=ep.revision)
            except InvalidAction as exc:
                rejected = dict(calls=response["calls"], error=str(exc))
                base.immutable(attempt_dir / "rejection.json", rejected)
                feedback.append(rejected)
                continue
            record = dict(decision=decision, attempt=attempt, stage=public["stage"], action=action,
                          response=result, thread_id=response["thread_id"], turn_id=response["turn_id"])
            base.immutable(transition, record)
            accepted.append(record)
            save(out / "state.private.json", ep.state())
            print(json.dumps(dict(decision=decision, action=action, potency_used=len(ep.measured),
                endpoint_used=len(ep.secondary_measured), terminal=ep.terminal)), flush=True)
            break
        else:
            failure = "protocol_failure_after_two_corrections"
            break
        save(out / "progress.json", dict(status="running", decisions=len(accepted), potency_used=len(ep.measured),
            secondary_used=len(ep.secondary_measured), potency_cap=conf["potency_cap"], secondary_cap=conf["secondary_cap"],
            stage=ep.stage, latest_action=accepted[-1]["action"], updated_unix=time.time()))
        base.check_sources(out)
    else:
        raise RuntimeError("Runner decision limit reached; infrastructure interruption")
    final = ep.evaluate()
    restored = protocol.SeparateBudgetEpisode.restore(data, json.loads(json.dumps(ep.state())))
    if restored.observation() != ep.observation() or restored.evaluate() != final:
        raise RuntimeError("Final state failed replay")
    result = dict(status="protocol_failure" if failure else "complete", failure=failure,
        model=conf["model"], effort=conf["effort"], target=conf["target"],
        environment_id=conf["environment_id"], decisions=len(accepted), initial_metrics=initial, final_metrics=final,
        joint_recall_change=final["joint_recall_percent"]-initial["joint_recall_percent"],
        potency_elite_recall_change=final["potency_elite_recall_percent"]-initial["potency_elite_recall_percent"],
        usage=base.usages(out), elapsed_this_process_seconds=time.time()-began,
        final_state_sha256=fingerprint(ep.state()), replay_verified=True,
        independent_call_threads=len({r["thread_id"] for r in accepted}))
    save(out / "result.json", result)
    save(out / "progress.json", dict(status=result["status"], decisions=len(accepted), potency_used=len(ep.measured),
        secondary_used=len(ep.secondary_measured), potency_cap=conf["potency_cap"], secondary_cap=conf["secondary_cap"],
        termination_reason=ep.terminal))
    print(json.dumps(result, indent=2), flush=True)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("prepare", "audit", "run"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--environment", type=Path, required=True)
    p.add_argument("--selection", type=Path, required=True)
    args = p.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with (out / "controller.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            conf = prepare(out, args.environment.resolve(), args.selection.resolve())
            if args.command == "prepare":
                print(json.dumps(conf, indent=2))
            else:
                asyncio.run(audit(out) if args.command == "audit" else rollout(out))
        except BaseException as exc:
            save(out / f"interruption-{int(time.time())}.json", dict(type=type(exc).__name__, message=str(exc),
                live_incomplete_attempts="Inspect started.json/SDK receipts before resuming; no blind retries."))
            raise


if __name__ == "__main__":
    main()
