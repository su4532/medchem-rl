"""JSON-lines controller: stdout is policy-safe; run-directory artifacts are private.

The model client receives stdout and returns only {"action": "C_..."} on stdin.
No filesystem, shell, network, or evaluator tool is exposed by this protocol.
This process is not itself an OS sandbox for an independently launched agent.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

from menu import ACTION_ERROR, VERSION, CONTEXT_SCHEMA, InvalidAction, MeasuredPool, MenuEpisode


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_manifest(path):
    manifest = json.loads(Path(path).read_text())
    if manifest.get("protocol") != VERSION:
        raise ValueError("Unsupported manifest protocol")
    for filename, expected in manifest["pins"].items():
        if digest(filename) != expected:
            raise ValueError("Frozen evidence or harness code changed: " + filename)
    for entry in manifest["environments"].values():
        if manifest["pins"].get(entry["path"]) != entry["sha256"]:
            raise ValueError("Environment is not pinned by manifest")
    if "context_schema" in manifest:
        if manifest["context_schema"] != CONTEXT_SCHEMA:
            raise ValueError("Unsupported task context schema")
        context_path = manifest["task_contexts_path"]
        if context_path not in manifest["pins"]:
            raise ValueError("Task contexts are not pinned")
        contexts = json.loads(Path(context_path).read_text())
        for name, entry in manifest["environments"].items():
            if entry.get("task_context") != contexts[name]["public"]:
                raise ValueError("Manifest context differs from reviewed context")
    return manifest


def save(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def serve(args):
    manifest_path = args.manifest.resolve()
    manifest = load_manifest(manifest_path)
    run_dir = args.run_dir.resolve()
    if args.resume:
        config = json.loads((run_dir / "run.json").read_text())
        if config["manifest_sha256"] != digest(manifest_path):
            raise ValueError("Resume manifest differs from original run")
        checkpoint = json.loads((run_dir / "state.private.json").read_text())
        if checkpoint["status"] == "invalid_action_limit":
            raise ValueError("Cannot resume a run stopped for invalid actions")
        pool = MeasuredPool.load(manifest["environments"][config["environment"]]["path"])
        episode = MenuEpisode.restore(pool, checkpoint["episode"])
        if episode.task_context != manifest["environments"][config["environment"]].get("task_context"):
            raise ValueError("Saved task context differs from manifest")
        invalid = checkpoint["invalid_actions"]
    else:
        if not args.environment:
            raise ValueError("--environment is required for a new run")
        pool = MeasuredPool.load(manifest["environments"][args.environment]["path"])
        episode = MenuEpisode(pool, budget=args.budget, menu_size=args.menu_size, seed=args.seed,
                              start_id=args.start, feedback=not args.no_feedback,
                              task_context=manifest["environments"][args.environment].get("task_context"))
        run_dir.mkdir(parents=True, exist_ok=False, mode=0o700)
        config = {"manifest": str(manifest_path), "manifest_sha256": digest(manifest_path),
                  "environment": args.environment, "protocol": VERSION,
                  "model": "external client; not supplied or invoked by controller"}
        save(run_dir / "run.json", config)
        invalid = 0

    def checkpoint(status):
        save(run_dir / "state.private.json", {"episode": episode.state(),
             "invalid_actions": invalid, "status": status})

    def output(value, log):
        line = json.dumps(value, separators=(",", ":"), allow_nan=False)
        log.write(json.dumps({"direction": "to_policy", "message": value}) + "\n")
        log.flush()
        print(line, flush=True)

    status = "running"
    with (run_dir / "messages.jsonl").open("a") as log:
        checkpoint(status)
        output({"observation": episode.observation()}, log)
        while not episode.observation()["terminated"]:
            # Bound input reads; overlong messages count as one invalid request.
            line = sys.stdin.readline(10001)
            if not line:
                status = "input_closed_incomplete"
                break
            too_long = len(line) > 10000
            if too_long and not line.endswith("\n"):
                while True:
                    tail = sys.stdin.readline(10001)
                    if not tail or tail.endswith("\n"):
                        break
            log.write(json.dumps({"direction": "from_policy", "text": line[:10000], "overlong": too_long}) + "\n")
            log.flush()
            try:
                if too_long:
                    raise InvalidAction(ACTION_ERROR)
                request = json.loads(line)
                transition = episode.step(request)
            except (json.JSONDecodeError, InvalidAction):
                invalid += 1
                status = "invalid_action_limit" if invalid >= 3 else "running"
                checkpoint(status)
                output({"error": ACTION_ERROR, "stopped": invalid >= 3}, log)
                if invalid >= 3:
                    break
            else:
                checkpoint("running")
                output(transition, log)
        if episode.observation()["terminated"]:
            status = "complete"
        checkpoint(status)
        metrics = episode.evaluation()
        metrics["run_status"] = status
        metrics["invalid_actions"] = invalid
        save(run_dir / "evaluation.private.json", metrics)
        save(run_dir / "menus.private.json", episode._menu_history)
    return 0 if status == "complete" else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--environment")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--budget", type=int, default=20)
    parser.add_argument("--menu-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--start")
    parser.add_argument("--no-feedback", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    try:
        return serve(args)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        # Operator stderr is not a model observation. Never serialize raw source
        # exceptions/paths or traceback into the policy stdout channel.
        print("Controller stopped: " + str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
