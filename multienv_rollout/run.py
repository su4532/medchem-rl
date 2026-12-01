"""One resumable Astra-low rollout and a zero-inference official-SDK wire audit."""
from __future__ import annotations

import argparse
import asyncio
import copy
import fcntl
import importlib.metadata
import json
import sys
import time
from pathlib import Path

from multienv.data import digest, fingerprint, save
from multienv.environment import InvalidAction
from . import protocol, sdk

PROJECT = Path(__file__).resolve().parents[2]


def immutable(path, value):
    path = Path(path)
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise RuntimeError(f"Immutable artifact changed: {path.name}")
    else:
        save(path, value)


def sources():
    paths = set(Path(__file__).parent / name for name in ("__init__.py", "protocol.py", "sdk.py", "run.py"))
    for module in list(sys.modules.values()):
        filename = getattr(module, "__file__", None)
        if filename:
            path = Path(filename).resolve()
            if path.suffix == ".py" and (path.is_relative_to(PROJECT / "harness") or path.is_relative_to(PROJECT / "medchem-rl/multienv")):
                paths.add(path)
    paths.add(PROJECT / "harness/isolated_codex.py")
    paths.add(PROJECT / "harness/clean-frontier-20261113/runtime/model-catalog.json")
    paths.add(PROJECT / "harness/clean-frontier-20261113/runtime/settings.json")
    return {str(p): digest(p) for p in sorted(paths)}


def check_sources(out):
    expected = json.loads((out / "source-hashes.json").read_text())
    if any(digest(path) != expected_hash for path, expected_hash in expected.items()):
        raise RuntimeError("Frozen rollout implementation changed")


def prepare(out):
    out.mkdir(parents=True, exist_ok=True)
    if (out / "configuration.json").exists():
        check_sources(out)
        return json.loads((out / "configuration.json").read_text())
    parent = PROJECT / "output/multienv-v1-20261130"
    manifest = json.loads((parent / "manifest.private.json").read_text())
    candidates = [r for r in manifest["environments"] if r["joint_status"] == "nonempty_certified"]
    row = min(candidates, key=lambda r: (r["compounds"], r["environment_id"]))
    path = parent / row["file"]
    if digest(path) != row["file_sha256"]:
        raise RuntimeError("Parent dataset changed")
    data = json.loads(path.read_text())
    cap = len(data["nodes"]) // 10
    data["total_budget"] = 2*cap
    data["assay_caps"] = dict(potency=cap, endpoint=cap)
    data["rollout_protocol"] = protocol.VERSION
    ep = protocol.SeparateBudgetEpisode(data)
    save(out / "environment.private.json", data)
    sdk.prepare_runtime(out / "runtime")
    conf = dict(protocol=protocol.VERSION, model=protocol.MODEL, effort=protocol.EFFORT,
        user_label="Astra light", sdk_version=importlib.metadata.version("openai-codex"),
        environment_id=row["environment_id"], target=row["target"], compounds=len(data["nodes"]),
        endpoint_recorded_compounds=row["goal_recorded_compounds"],
        confirmed_joint_qualifiers=len(ep.joint), start_id=data["start_id"], seed=0,
        selection="Smallest compound count, then environment ID, among the six confirmed nonempty multienv cases; no model outcomes used.",
        potency_cap=cap, secondary_cap=cap,
        budget="Separate floor(0.10*N) caps for potency and secondary compound-endpoint assays; both use full N; starting potency counts against its cap; no transfer.",
        model_call_boundary="Fresh persistent official-SDK thread per stage/attempt; observed ledger plus accepted short decision sentences only.",
        invalid_actions="No charge; up to two corrections per stage, then protocol failure; raw attempts retained.",
        infrastructure="Preserve and halt on incomplete attempt; no blind retry and no failure-zero imputation.",
        environment_fingerprint=fingerprint(data), parent_manifest_sha256=digest(parent / "manifest.private.json"),
        parent_environment_sha256=row["file_sha256"], calls_authorized="One rollout; offline wire audit has zero live inference.")
    save(out / "configuration.json", conf)
    save(out / "source-hashes.json", sources())
    save(out / "initial-observation.json", ep.observation())
    save(out / "progress.json", dict(status="prepared", decisions=0, potency_used=1, secondary_used=0,
        potency_cap=cap, secondary_cap=cap))
    return conf


def example_action(public):
    stage = public["stage"]
    args = dict(rationale="Choose a legal offline audit action.")
    if stage == "mode":
        return "choose_mode", dict(mode=public["available_modes"][0], **args)
    if stage == "potency_branch":
        option = public["branch_options"][0]
        return "branch", dict(branch_compound_id=option["compound_id"], exact_jumps=option["available_exact_jumps"][0], **args)
    if stage == "potency_selection":
        return "assay_potency", dict(compound_id=public["available_choices"][0]["compound_id"], **args)
    option = public["available_choices"][0]
    return "assay_endpoint", dict(compound_id=option["compound_id"], endpoint_id=option["available_endpoints"][0], **args)


def mock_response(body):
    state_text = [x for x in body["input"] if x.get("role") == "developer"][-1]["content"][0]["text"]
    state = json.loads(state_text.split("Current stage and state:\n", 1)[1])
    name, args = example_action(state)
    tool = dict(type="function_call", id="fc_mock", call_id="call_mock", name=name, namespace="medchem",
                arguments=json.dumps(args), status="completed")
    reason = dict(type="reasoning", id="rs_mock", summary=[], encrypted_content="OFFLINE_PRIVATE_REASONING_CANARY")
    response = dict(id="resp_mock", object="response", status="completed", model=body["model"], output=[reason, tool],
        usage=dict(input_tokens=2000, output_tokens=30, total_tokens=2030, input_tokens_details=dict(cached_tokens=0),
                   output_tokens_details=dict(reasoning_tokens=10)))
    events = [dict(type="response.created", response=dict(response, status="in_progress", output=[]))]
    for index, item in enumerate(response["output"]):
        events += [dict(type="response.output_item.added", output_index=index, item=item),
                   dict(type="response.output_item.done", output_index=index, item=item)]
    events.append(dict(type="response.completed", response=response))
    return "".join("data: "+json.dumps(e)+"\n\n" for e in events).encode()


async def audit(out):
    sdk.require_isolation()
    conf = prepare(out)
    target = out / "offline-audit"
    if (target / "audit.json").exists():
        return json.loads((target / "audit.json").read_text())
    data = json.loads((out / "environment.private.json").read_text())
    # Unscored fixture changes only the start to ensure all four tool stages exist.
    key = data["secondary_objectives"][0]["endpoint_id"]
    data["start_id"] = sorted(data["endpoints"][key]["measurements"])[0]
    states = []
    ep = protocol.SeparateBudgetEpisode(data)
    states.append(ep.observation())
    ep.step(dict(action="choose_mode", mode="potency", rationale="Explore the graph."))
    states.append(ep.observation())
    name, args = example_action(ep.observation())
    ep.step(dict(action=name, **args))
    states.append(ep.observation())
    other = protocol.SeparateBudgetEpisode(data)
    other.step(dict(action="choose_mode", mode="endpoint", rationale="Inspect a secondary endpoint."))
    states.append(other.observation())
    reports = []
    for i, public in enumerate(states):
        directory = target / f"case-{i:02d}-{public['stage']}"
        save(directory / "public.json", public)
        response = await sdk.call(out / "runtime", directory, public, protocol.MODEL, effort=protocol.EFFORT,
                                  timeout=60, _mock=mock_response)
        original = json.loads((directory / "sdk-wire-request.json").read_text())
        wire = json.loads((directory / "upstream-wire-request.json").read_text())
        assert wire == protocol.transform(original, public, protocol.MODEL, protocol.EFFORT)
        assert wire["model"] == conf["model"] and wire["reasoning"]["effort"] == conf["effort"]
        assert all(s not in json.dumps(wire) for s in ("AGENTS.md", "OFFLINE_PRIVATE_REASONING_CANARY", "certified_joint_node_ids"))
        messages = [x for x in wire["input"] if x.get("type") == "message"]
        assert "".join(x["content"][0]["text"] for x in messages[1:]) == protocol.render_input(public)
        assert not wire.get("previous_response_id")
        assert await sdk.call(out / "runtime", directory, public, protocol.MODEL, effort=protocol.EFFORT,
                              timeout=60, _mock=mock_response) == response
        protocol.decode_calls(response["calls"])
        reports.append(dict(stage=public["stage"], thread_id=response["thread_id"], effort=wire["reasoning"]["effort"]))
    assert len({r["thread_id"] for r in reports}) == 4
    for change in ("model", "effort", "continuation", "reasoning", "instructions", "tools"):
        bad = copy.deepcopy(original)
        if change == "model": bad["model"] = "incorrect-model"
        elif change == "effort": bad["reasoning"]["effort"] = "high"
        elif change == "continuation": bad["previous_response_id"] = "previous"
        elif change == "reasoning": bad["input"].append(dict(type="reasoning", encrypted_content="PRIVATE"))
        elif change == "tools": bad["tools"] = [dict(name="shell")]
        else: next(x for x in bad["input"] if x.get("role") == "developer")["content"][0]["text"] += " AGENTS"
        try:
            protocol.transform(bad, public, protocol.MODEL, protocol.EFFORT)
        except ValueError:
            pass
        else:
            raise AssertionError(change)
    check_sources(out)
    report = dict(status="PASS", live_inference_calls=0, official_sdk_generations=4, stages=reports,
        checks=["Actual official-SDK wire messages and effort", "Only supplied native environment tools",
                "Fresh persistent isolated threads", "No inherited instructions or prior reasoning",
                "Exact public-content delivery", "Local evidence replay", "Adversarial wire mutations rejected"],
        configuration_sha256=digest(out / "configuration.json"))
    save(target / "audit.json", report)
    print(json.dumps(report), flush=True)
    return report


def usages(out):
    totals = {}
    for path in sorted((out / "decisions").glob("decision-*/attempt-*/response.json")):
        usage = json.loads(path.read_text()).get("token_usage", {}).get("last", {})
        for key, value in usage.items():
            if isinstance(value, (int, float)):
                totals[key] = totals.get(key, 0) + value
    return totals


async def rollout(out):
    sdk.require_isolation()
    conf = prepare(out)
    audit_report = json.loads((out / "offline-audit/audit.json").read_text())
    if audit_report["status"] != "PASS" or audit_report["live_inference_calls"] != 0:
        raise RuntimeError("Offline wire audit required")
    if (out / "result.json").exists():
        return json.loads((out / "result.json").read_text())
    immutable(out / "isolation.json", dict(codex_home=str(sdk.require_isolation()), inherited_instructions=False))
    data = json.loads((out / "environment.private.json").read_text())
    if fingerprint(data) != conf["environment_fingerprint"]:
        raise RuntimeError("Derived run environment changed")
    ep = protocol.SeparateBudgetEpisode(data, seed=conf["seed"])
    initial = ep.evaluate()
    accepted, failure = [], None
    began = time.time()
    for decision in range(200):
        if ep.terminal:
            break
        directory = out / "decisions" / f"decision-{decision:03d}"
        public = ep.observation()
        immutable(directory / "observation.json", public)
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
            immutable(attempt_dir / "public.json", request_public)
            response = await sdk.call(out / "runtime", attempt_dir, request_public, conf["model"],
                                      effort=conf["effort"], timeout=1850)
            try:
                action = protocol.decode_calls(response["calls"])
                result = ep.step(action, request_id=f"decision-{decision}", expected_revision=ep.revision)
            except InvalidAction as exc:
                rejected = dict(calls=response["calls"], error=str(exc))
                immutable(attempt_dir / "rejection.json", rejected)
                feedback.append(rejected)
                continue
            record = dict(decision=decision, attempt=attempt, stage=public["stage"], action=action,
                          response=result, thread_id=response["thread_id"], turn_id=response["turn_id"])
            immutable(transition, record)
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
        check_sources(out)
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
        usage=usages(out), elapsed_this_process_seconds=time.time()-began,
        final_state_sha256=fingerprint(ep.state()), replay_verified=True,
        independent_call_threads=len({r["thread_id"] for r in accepted}))
    save(out / "result.json", result)
    save(out / "progress.json", dict(status=result["status"], decisions=len(accepted), potency_used=len(ep.measured),
        secondary_used=len(ep.secondary_measured), potency_cap=conf["potency_cap"], secondary_cap=conf["secondary_cap"],
        termination_reason=ep.terminal))
    print(json.dumps(result, indent=2), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("prepare", "audit", "run"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with (out / "controller.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            if args.command == "prepare":
                print(json.dumps(prepare(out), indent=2))
            else:
                asyncio.run(audit(out) if args.command == "audit" else rollout(out))
        except BaseException as exc:
            save(out / f"interruption-{int(time.time())}.json", dict(type=type(exc).__name__, message=str(exc),
                live_incomplete_attempts="Inspect existing started.json/SDK receipts before resuming; no blind retries."))
            raise


if __name__ == "__main__":
    main()
