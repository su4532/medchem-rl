"""Immutable 10-environment Astra/Luna pilot for the two-stage exact-jump protocol."""
from __future__ import annotations

import argparse
import ast
import asyncio
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version as package_version
import json
from pathlib import Path
import shutil
from statistics import mean

from benchmark import digest, save
import exact_jump_codex as codex
from exact_jump_protocol import (ASSAY_COST, REWARD_VERSION, VERSION, ExactJumpEpisode,
    InvalidToolCall, branch_decision, branch_public, fingerprint, render_input,
    selection_decision, selection_public)

HERE = Path(__file__).resolve().parent
SOURCE_MANIFEST = HERE / "decile-start-under100um-20261116/manifest.private.json"
PILOT_SELECTION = HERE / "memory-rationale-pilot-20261113/manifest.private.json"
MODELS = ["gpt-6-astra", "gpt-6-luna"]


def immutable(path, value):
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise RuntimeError("Saved evidence differs: " + str(path))
    else:
        save(path, value)


def source_paths():
    pending = [Path(__file__), HERE / "exact_jump_protocol.py", HERE / "exact_jump_codex.py",
               HERE / "exact_jump_preflight.py", HERE / "exact_jump_viewer.py"]
    visited = set()
    while pending:
        path = pending.pop().resolve()
        if path in visited or not path.exists():
            continue
        visited.add(path)
        for node in ast.walk(ast.parse(path.read_text())):
            names = ([item.name for item in node.names] if isinstance(node, ast.Import) else
                     [node.module] if isinstance(node, ast.ImportFrom) and node.module else [])
            for name in names:
                candidate = HERE / (name.split(".")[0] + ".py")
                if candidate.exists():
                    pending.append(candidate)
    visited.update((HERE.parent / "pilot/medchem_env").glob("*.py"))
    return sorted(visited)


def pilot_manifest():
    source = json.loads(SOURCE_MANIFEST.read_text())
    selected = json.loads(PILOT_SELECTION.read_text())["environments"]
    missing = set(selected) - set(source["environments"])
    if missing:
        raise RuntimeError("Pilot environments absent from current start manifest: " + repr(sorted(missing)))
    return dict(start_policy=source["start_policy"], selection_provenance=dict(
        policy="Established 10-environment pilot IDs; current weakest-decile-below-100uM starts",
        environment_ids=list(selected), source_manifest=str(SOURCE_MANIFEST),
        selection_manifest=str(PILOT_SELECTION)),
        environments={eid: source["environments"][eid] for eid in selected})


def prepare(root, audit):
    root = root.resolve()
    if (root / "configuration.json").exists():
        raise RuntimeError("Prepared protocol is immutable; use a new run directory")
    report = json.loads(audit.read_text())
    paths = source_paths()
    hashes = {str(path): digest(path) for path in paths}
    if (report.get("status") != "PASS" or report.get("source_files") != hashes
            or report.get("sdk_executable_sha256") != digest(codex.base.sdk.executable())):
        raise RuntimeError("Offline audit does not match this exact source and SDK runtime")
    if report.get("conditions") != [dict(model=model, effort="high") for model in MODELS]:
        raise RuntimeError("Offline audit did not cover both pilot conditions")
    root.mkdir(parents=True)
    save(root / "manifest.private.json", pilot_manifest())
    shutil.copy2(audit, root / "wire-audit.json")
    codex.prepare_runtime(root / "runtime")
    source = root / "source"
    source.mkdir()
    for path in paths:
        target = source / path.relative_to(HERE.parent)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    config = dict(protocol=VERSION, status="prepared_not_run", models=MODELS,
        effort="high", environments=10, repeats=1, expected_episodes=20,
        references="none", history="Fresh call at each branch and selection stage; measured ledger and both prior rationales retained; hidden reasoning and old candidate menus excluded.",
        action_space="Choose a measured branch point and exact shortest-path distance 1, 2, or 3, then assay any unmeasured endpoint at exactly that distance.",
        intermediate_nodes="Neither displayed nor measured; only the selected endpoint is appended.",
        empty_pair_mask="Stage one shows which distances have at least one unmeasured endpoint, without counts.",
        invalid_action="Episode protocol failure without assay charge; no repair or retry.",
        assay_budget=75, assay_cost_per_measurement=ASSAY_COST,
        reward_protocol=REWARD_VERSION, source_files=hashes,
        manifest_sha256=digest(root / "manifest.private.json"),
        audit_sha256=digest(root / "wire-audit.json"),
        sdk_version=package_version("openai-codex"),
        sdk_executable_sha256=digest(codex.base.sdk.executable()),
        runtime_files={str(path): digest(path) for path in (root / "runtime").glob("*") if path.is_file()})
    save(root / "configuration.json", config)
    rows = json.loads((root / "manifest.private.json").read_text())["environments"]
    first = ExactJumpEpisode(next(iter(rows.values())))
    sample = branch_public(first, [])
    save(root / "example-branch-input.json", sample)
    (root / "example-branch-input.txt").write_text(render_input(sample))
    print(json.dumps(dict(status="prepared_not_run", output=str(root), episodes=20)))


def check(root):
    config = json.loads((root / "configuration.json").read_text())
    if config["protocol"] != VERSION or digest(root / "manifest.private.json") != config["manifest_sha256"]:
        raise RuntimeError("Protocol or manifest changed")
    if digest(root / "wire-audit.json") != config["audit_sha256"]:
        raise RuntimeError("Wire audit changed")
    for group in ("source_files", "runtime_files"):
        for path, sha in config[group].items():
            if digest(path) != sha:
                raise RuntimeError("Frozen source/runtime changed: " + path)
    if package_version("openai-codex") != config["sdk_version"]:
        raise RuntimeError("Codex SDK version changed")
    if digest(codex.base.sdk.executable()) != config["sdk_executable_sha256"]:
        raise RuntimeError("Codex executable changed")
    return config


def usage(stage, index, value):
    last = (value or {}).get("last", {})
    return dict(stage=stage, decision=index, input_tokens=last.get("inputTokens"),
                cached_input_tokens=last.get("cachedInputTokens"),
                output_tokens=last.get("outputTokens"),
                reasoning_output_tokens=last.get("reasoningOutputTokens"))


async def episode(root, row, model, config, policy=None):
    directory = root / "episodes" / model / row["environment_id"]
    directory.mkdir(parents=True, exist_ok=True)
    ep = ExactJumpEpisode(row)
    history, usages, cycle = [], [], 0
    while ep.termination_reason is None:
        turn = directory / f"cycle-{cycle:03d}"
        branch_dir = turn / "branch"
        branch_dir.mkdir(parents=True, exist_ok=True)
        branch_input = branch_public(ep, history)
        immutable(branch_dir / "input.json", branch_input)
        input_text = render_input(branch_input)
        if (branch_dir / "input.txt").exists() and (branch_dir / "input.txt").read_text() != input_text:
            raise RuntimeError("Saved branch input differs")
        if not (branch_dir / "input.txt").exists():
            (branch_dir / "input.txt").write_text(input_text)
        try:
            response = (await policy(branch_input, branch_dir, model) if policy else
                        await codex.call(root / "runtime", branch_dir, branch_input, model,
                                         effort=config["effort"]))
            branch = branch_decision(response["calls"], ep)
        except InvalidToolCall as exc:
            failure = dict(kind="invalid_branch_action", cycle=cycle, message=str(exc))
            immutable(branch_dir / "protocol-failure.json", failure)
            result = dict(status="protocol_failure", failure=failure, metrics=ep.evaluation())
            result["metrics"]["model_decisions"] = len(usages) + 1
            immutable(directory / "evaluation.private.json", result)
            return result
        usages.append(usage("branch", len(usages) + 1, response.get("token_usage")))
        if branch["tool"] == "stop":
            ep.stop()
            immutable(branch_dir / "transition.private.json", dict(
                input_sha256=fingerprint(branch_input), response_sha256=fingerprint(response),
                decision=branch, transition=dict(action="STOP", observation=ep.observation())))
            break
        immutable(branch_dir / "transition.private.json", dict(
            input_sha256=fingerprint(branch_input), response_sha256=fingerprint(response), decision=branch,
            candidate_count=len(ep.candidates(branch["branch_compound_id"], branch["exact_jumps"]))))

        selection_dir = turn / "selection"
        selection_dir.mkdir(exist_ok=True)
        selection_input = selection_public(ep, history, branch)
        immutable(selection_dir / "input.json", selection_input)
        selection_text = render_input(selection_input)
        if (selection_dir / "input.txt").exists() and (selection_dir / "input.txt").read_text() != selection_text:
            raise RuntimeError("Saved selection input differs")
        if not (selection_dir / "input.txt").exists():
            (selection_dir / "input.txt").write_text(selection_text)
        try:
            response = (await policy(selection_input, selection_dir, model) if policy else
                        await codex.call(root / "runtime", selection_dir, selection_input, model,
                                         effort=config["effort"]))
            selected = selection_decision(response["calls"], ep, branch)
        except InvalidToolCall as exc:
            failure = dict(kind="invalid_selection_action", cycle=cycle, message=str(exc), branch=branch)
            immutable(selection_dir / "protocol-failure.json", failure)
            result = dict(status="protocol_failure", failure=failure, metrics=ep.evaluation())
            result["metrics"]["model_decisions"] = len(usages) + 1
            immutable(directory / "evaluation.private.json", result)
            return result
        transition = ep.assay(branch["branch_compound_id"], branch["exact_jumps"], selected["compound_id"])
        immutable(selection_dir / "transition.private.json", dict(
            input_sha256=fingerprint(selection_input), response_sha256=fingerprint(response),
            decision=selected, transition=transition))
        history.append(dict(compound_id=selected["compound_id"],
            branch_compound_id=branch["branch_compound_id"], exact_jumps=branch["exact_jumps"],
            branch_rationale=branch["rationale"], selection_rationale=selected["rationale"]))
        usages.append(usage("selection", len(usages) + 1, response.get("token_usage")))
        save(directory / "state.private.json", ep.state())
        save(directory / "context-usage.json", dict(decisions=usages))
        cycle += 1
    metrics = ep.evaluation()
    metrics["model_decisions"] = len(usages)
    metrics["jump_counts"] = dict(Counter(str(item["exact_jumps"]) for item in history))
    result = dict(status="complete", model=model, metrics=metrics, history=history)
    immutable(directory / "evaluation.private.json", result)
    save(directory / "context-usage.json", dict(decisions=usages))
    return result


async def launch(root, concurrency=4):
    config = check(root)
    codex.require_isolation()
    rows = json.loads((root / "manifest.private.json").read_text())["environments"]
    jobs = [(row, model) for row in rows.values() for model in config["models"]]
    queue = asyncio.Queue()
    for job in jobs:
        queue.put_nowait(job)
    states, hold = {}, root / "controller-hold.json"
    semaphore = asyncio.Semaphore(concurrency)

    async def run_one(row, model):
        key = model + "/" + row["environment_id"]
        directory = root / "episodes" / key
        if (directory / "evaluation.private.json").exists():
            value = json.loads((directory / "evaluation.private.json").read_text())
            states[key] = dict(status=value["status"], reused=True)
            return
        if (directory / "infrastructure-interruption.json").exists():
            states[key] = dict(status="interrupted", reused=True)
            return
        states[key] = dict(status="running", started=datetime.now(timezone.utc).isoformat())
        try:
            async with semaphore:
                value = await episode(root, row, model, config)
        except Exception as exc:
            failure = dict(kind="infrastructure_interruption", error_type=type(exc).__name__,
                           message=str(exc), episode=key,
                           time=datetime.now(timezone.utc).isoformat())
            directory.mkdir(parents=True, exist_ok=True)
            save(directory / "infrastructure-interruption.json", failure)
            if not hold.exists():
                save(hold, failure)
            states[key] = dict(status="interrupted", error=str(exc))
        else:
            states[key] = dict(status=value["status"], assays=value["metrics"]["query_count"],
                               reward=value["metrics"]["net_reward"])

    pending = list(jobs)
    while pending and not hold.exists():
        batch, pending = pending[:concurrency], pending[concurrency:]
        await asyncio.gather(*(run_one(*job) for job in batch))
        report(root)
    save(root / "progress.json", dict(states=states, queued=len(pending), held=hold.exists()))
    return report(root)


def report(root):
    config = json.loads((root / "configuration.json").read_text())
    rows = json.loads((root / "manifest.private.json").read_text())["environments"]
    records = []
    for model in config["models"]:
        for eid in rows:
            directory = root / "episodes" / model / eid
            record = dict(model=model, environment=eid, status="pending")
            if (directory / "evaluation.private.json").exists():
                value = json.loads((directory / "evaluation.private.json").read_text())
                record.update(status=value["status"], metrics=value["metrics"])
            elif (directory / "infrastructure-interruption.json").exists():
                record["status"] = "interrupted"
            elif directory.exists():
                record["status"] = "started"
            records.append(record)
    counts = dict(Counter(record["status"] for record in records))
    models = {}
    for model in config["models"]:
        group = [record for record in records if record["model"] == model]
        complete = [record for record in group if record["status"] == "complete"]
        models[model] = dict(expected=len(group), counts=dict(Counter(r["status"] for r in group)),
            completed_mean_net_reward=mean(r["metrics"]["net_reward"] for r in complete) if complete else None,
            completed_mean_assays=mean(r["metrics"]["query_count"] for r in complete) if complete else None)
    finished = counts.get("complete", 0) + counts.get("protocol_failure", 0) == len(records)
    value = dict(updated=datetime.now(timezone.utc).isoformat(),
        status="complete" if counts.get("complete") == len(records) else
               "finished_with_protocol_failures" if finished else "partial",
        protocol=VERSION, environments=len(rows), expected_episodes=len(records), counts=counts,
        models=models, episodes=records,
        interpretation="Model means include completed episodes only; failures and interruptions remain explicit.")
    save(root / "summary.json", value)
    return value


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "run", "report"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--audit", type=Path)
    parser.add_argument("--concurrency", type=int, default=4)
    args = parser.parse_args()
    root = args.output.resolve()
    if args.command == "prepare":
        if args.audit is None:
            parser.error("prepare requires --audit")
        prepare(root, args.audit.resolve())
    elif args.command == "run":
        print(json.dumps(asyncio.run(launch(root, args.concurrency))))
    else:
        print(json.dumps(report(root)))
