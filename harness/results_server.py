"""Read-only localhost dashboard for an existing benchmark run."""
from __future__ import annotations

import argparse
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

HERE = Path(__file__).resolve().parent
RL_RESULTS = HERE.parent / "rl_smoke/results/thinking-stop-v2"
RL_RUNS = {"v2": RL_RESULTS, "v3": HERE.parent / "rl_smoke/results/explicit-prompt-v3",
           "qwen32b": HERE.parent / "rl_smoke/results/size-check-20261031/qwen32b",
           "qwen4b": HERE.parent / "rl_smoke/results/size-check-20261031/qwen4b"}


def read_json(path, default=None):
    if not path.exists():
        return default
    return json.loads(path.read_text())


def read_jsonl(path):
    if not path.exists():
        return []
    records = []
    lines = path.read_text().splitlines()
    for index, line in enumerate(lines):
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            # The controller may currently be writing the final JSONL record.
            if index == len(lines) - 1:
                break
            raise
        records.append(record)
    return records


def public_observations(path):
    observations = {}
    for record in read_jsonl(path):
        if record.get("direction") == "to_policy":
            obs = record.get("message", {}).get("observation")
            if obs is not None:
                observations[obs["query_count"]] = obs
    return [observations[k] for k in sorted(observations)]


def episode_directory(run_dir, baseline_dir, episode, policy):
    """Resolve only an episode enumerated in this dashboard's configuration."""
    config = read_json(run_dir / "benchmark.json")
    allowed = {f"{name}--seed-{seed}" for name in config["environments"] for seed in config["seeds"]}
    if episode not in allowed or policy not in ("model", "random"):
        raise ValueError("Unknown episode or policy")
    root = run_dir if policy == "model" else baseline_dir
    if root is None:
        raise ValueError("No baseline is configured")
    return root / episode


def group_turns(records):
    """Pair actual actions and feedback; resumed observations do not invent turns."""
    turns, previous, pending = [], None, None
    for record in records:
        if record.get("direction") == "from_policy":
            if pending is not None:
                turns.append(pending)
            pending = {"before": previous, "action_text": record["text"], "feedback": None}
        elif record.get("direction") == "to_policy":
            message = record["message"]
            if pending is not None:
                pending["feedback"] = message
                turns.append(pending)
                pending = None
            if "observation" in message:
                previous = message
    if pending is not None:
        turns.append(pending)
    elif previous and not previous["observation"].get("terminated"):
        # Expose an in-flight request without pretending an action was taken.
        turns.append({"before": previous, "action_text": None, "feedback": None})
    return turns


def transcript(directory, episode, policy, step=0):
    records = read_jsonl(directory / "messages.jsonl")
    turns = group_turns(records)
    index = []
    for number, turn in enumerate(turns):
        observation = (turn["before"] or {}).get("observation", {})
        try:
            action = json.loads(turn["action_text"]) if turn["action_text"] else None
        except json.JSONDecodeError:
            action = None
        selected_id = action.get("action") if isinstance(action, dict) else None
        feedback = turn["feedback"] or {}
        acquired = feedback.get("observation", {}).get("observed", [])
        molecule = next((m for m in acquired if m["id"] == selected_id), None)
        status = "rejected" if "error" in feedback else "complete" if "observation" in feedback else "awaiting_feedback" if turn["action_text"] else "awaiting_reply"
        index.append({"index": number, "query_before": observation.get("query_count", 0),
            "selection_number": observation.get("query_count", 0) + 1, "status": status,
            "selected_id": selected_id, "measurement": molecule.get("measurement") if molecule else None,
            "reward": feedback.get("reward")})
    if step < 0 or (turns and step >= len(turns)):
        raise ValueError("Unknown transcript step")
    detail = None
    if turns:
        detail = {**turns[step], **index[step]}
        prefix = directory / f"api-{detail['query_before']:03d}"
        detail["request"] = read_json(Path(str(prefix) + ".request.json")) if policy == "model" else None
        detail["response"] = read_json(Path(str(prefix) + ".response.json")) if policy == "model" else None
        detail["events"] = read_jsonl(Path(str(prefix) + ".events.jsonl")) if policy == "model" else []
        outputs = (detail["response"] or {}).get("response", {}).get("output", [])
        reply = "\n".join(b["text"] for item in outputs if item.get("type") == "message"
                          for b in item.get("content", []) if b.get("type") == "output_text")
        try:
            detail["decision"] = json.loads(reply).get("decision") if reply else None
        except (ValueError, AttributeError):
            detail["decision"] = None
        detail["reasoning_summaries"] = [block["text"] for item in outputs if item.get("type") == "reasoning"
                                         for block in item.get("summary", []) if block.get("type") == "summary_text"]
        before = (detail["before"] or {}).get("observation", {})
        detail["selected_candidate"] = next((c for c in before.get("candidates", [])
                                             if c["id"] == detail["selected_id"]), None)
    return {"episode": episode, "policy": policy, "records": len(records),
            "turns": index, "step": detail, "status": read_json(directory / "state.private.json", {}).get("status", "queued")}


def snapshot(run_dir, baseline_dir=None):
    config = read_json(run_dir / "benchmark.json")
    if not config:
        raise ValueError("Benchmark configuration unavailable")
    summary = read_json(run_dir / "summary.private.json", {"episodes": []})
    baseline = read_json(baseline_dir / "summary.private.json", {"episodes": []}) if baseline_dir else {"episodes": []}
    completed = {(r["environment"], r["seed"]): r for r in summary["episodes"]}
    controls = {(r["environment"], r["seed"]): r for r in baseline["episodes"]}
    rows, usage, tool_counts = [], {"input_tokens": 0, "output_tokens": 0}, []
    for name in config["environments"]:
        for seed in config["seeds"]:
            directory = run_dir / f"{name}--seed-{seed}"
            state = read_json(directory / "state.private.json")
            observations = public_observations(directory / "messages.jsonl")
            latest = observations[-1] if observations else None
            entry = completed.get((name, seed))
            metrics = entry["metrics"] if entry else read_json(directory / "evaluation.private.json")
            queries = max(latest["query_count"] if latest else 0,
                          len(state["episode"]["selected_ids"]) - 1 if state else 0)
            status = state["status"] if state else "queued"
            status = "complete" if entry and entry["status"] == "complete" else status
            files = [p for p in directory.glob("*") if p.is_file()]
            last_activity = max((p.stat().st_mtime for p in files), default=None)
            if status == "running" and last_activity and time.time() - last_activity > 180:
                status = "no_recent_update"
            curve = [{"query": o["query_count"], "value": o["best_p_activity"]}
                     for o in observations if o.get("best_p_activity") is not None]
            initial = curve[0]["value"] if curve else None
            best = curve[-1]["value"] if curve else None
            control = controls.get((name, seed))
            matched = False
            if control and state:
                c = control["metrics"]
                episode = state["episode"]
                matched = all((c.get("start_id") == episode["selected_ids"][0],
                    c.get("budget") == episode["budget"], c.get("menu_size") == episode["menu_size"],
                    c.get("protocol") == episode["protocol"], c.get("feedback") == episode["feedback"]))
            responses = list(directory.glob("api-*.response.json"))
            for response_path in responses:
                response = read_json(response_path)
                for key in usage:
                    usage[key] += response["response"].get("usage", {}).get(key, 0)
                tool_counts.append(response.get("transport", {}).get("tool_events"))
            rows.append({"key": f"{name}--seed-{seed}", "environment": name, "seed": seed,
                "status": status, "queries": queries, "budget": config["budget"],
                "initial": initial, "best": best, "gain": best - initial if best is not None else None,
                "curve": curve, "metrics": metrics, "observation": latest,
                "baseline": control["metrics"] if matched else None,
                "baseline_matched": matched, "last_activity": last_activity,
                "responses_audited": len(responses)})
    return {"generated_at": time.time(), "config": config, "summary": summary,
        "episodes": rows, "usage": usage,
        "completed": sum(r["status"] == "complete" for r in rows),
        "total": len(rows), "queries": sum(r["queries"] for r in rows),
        "query_budget": sum(r["budget"] for r in rows),
        "responses_audited": len(tool_counts),
        "tool_events": sum(tool_counts) if tool_counts and all(v is not None for v in tool_counts) else None}


def make_server(run_dir, baseline_dir=None, port=8781, explanations_dir=None):
    configured_runs = {"original": ("Original · action only", run_dir)}
    if explanations_dir is not None:
        configured_runs["explained"] = ("New · decision explanations", explanations_dir)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            host = self.headers.get("Host", "")
            if host not in {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}:
                self.send_error(403)
                return
            url = urlsplit(self.path)
            path = url.path
            filename = None
            query = parse_qs(url.query)
            run_id = query.get("run", ["original"])[0]
            if run_id not in configured_runs:
                self.send_error(400, "Unknown benchmark run")
                return
            selected_run = configured_runs[run_id][1]
            rl_run_id = query.get("rlrun", ["v2"])[0]
            if (path.startswith('/api/rl/') or path in ('/rl','/rl/')) and rl_run_id not in RL_RUNS:
                self.send_error(400, "Unknown prompt comparison run")
                return
            rl_results = RL_RUNS.get(rl_run_id, RL_RESULTS)
            if path.startswith('/api/rl/') and not (rl_results / 'prompt-display.json').exists():
                self.send_error(503, "Run is still being prepared")
                return
            if path == "/":
                body, mime = (HERE / "results.html").read_bytes(), "text/html; charset=utf-8"
            elif path in ("/rl", "/rl/"):
                body, mime = (HERE / "rl_results.html").read_bytes(), "text/html; charset=utf-8"
            elif path == "/api/rl/review":
                body, mime = (rl_results / "reasoning-review.json").read_bytes(), "application/json"
            elif path == "/api/rl/prompts":
                body, mime = (rl_results / "prompt-display.json").read_bytes(), "application/json"
            elif path == "/api/rl/log":
                mode = query.get("mode", ["traversal"])[0]
                if mode not in {"traversal", "contacts"}:
                    self.send_error(400, "Unknown RL mode")
                    return
                body, mime = (rl_results / mode / "rollouts.jsonl").read_bytes(), "application/x-ndjson"
                filename = f"qwen-{rl_run_id}-{mode}-rollouts.jsonl"
            elif path in ("/transcripts.js", "/graph.js", "/graph.css"):
                body = (HERE / path[1:]).read_bytes()
                mime = "text/css; charset=utf-8" if path.endswith(".css") else "text/javascript; charset=utf-8"
            elif path == "/api/results":
                try:
                    payload = snapshot(selected_run, baseline_dir)
                    payload["run_id"] = run_id
                    payload["available_runs"] = [{"id": key, "label": value[0]} for key, value in configured_runs.items()
                                                 if (value[1] / "benchmark.json").exists()]
                    body = json.dumps(payload, allow_nan=False).encode()
                except (OSError, ValueError, KeyError):
                    self.send_error(503, "Results temporarily unavailable; retry shortly")
                    return
                mime = "application/json"
            elif path in ("/api/transcript", "/api/transcript/log"):
                try:
                    episode = query.get("episode", [""])[0]
                    policy = query.get("policy", ["model"])[0]
                    directory = episode_directory(selected_run, baseline_dir, episode, policy)
                    if path.endswith("/log"):
                        logfile = directory / "messages.jsonl"
                        if not logfile.exists():
                            self.send_error(404, "No transcript has been recorded")
                            return
                        body, mime = logfile.read_bytes(), "application/x-ndjson"
                        filename = f"{run_id}-{episode}-{policy}-messages.jsonl"
                    else:
                        body = json.dumps(transcript(directory, episode, policy,
                            int(query.get("step", ["0"])[0])), allow_nan=False).encode()
                        mime = "application/json"
                except ValueError:
                    self.send_error(400, "Invalid transcript selection")
                    return
                except (OSError, KeyError):
                    self.send_error(503, "Transcript temporarily unavailable")
                    return
            elif path in ("/api/graph", "/api/graph/structure"):
                try:
                    from graph_view import graph_payload, structure_svg
                    config = read_json(selected_run / "benchmark.json")
                    episode = query.get("episode", [""])[0]
                    policy = query.get("policy", ["model"])[0]
                    directory = episode_directory(selected_run, baseline_dir, episode, policy)
                    name = next(name for name in config["environments"] for seed in config["seeds"]
                                if episode == f"{name}--seed-{seed}")
                    if path.endswith("/structure"):
                        body = structure_svg(config["manifest"], name, int(query.get("node", ["-1"])[0]))
                        mime = "image/svg+xml"
                    else:
                        payload = graph_payload(config, name, public_observations(directory / "messages.jsonl"))
                        payload.update(episode=episode, policy=policy, run_id=run_id)
                        body = json.dumps(payload, allow_nan=False).encode()
                        mime = "application/json"
                except (ValueError, StopIteration, IndexError):
                    self.send_error(400, "Invalid graph selection")
                    return
                except (OSError, KeyError):
                    self.send_error(503, "Graph layout temporarily unavailable")
                    return
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            if filename:
                self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(body)

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=HERE / "runs/luna-codex-context-v3")
    parser.add_argument("--baseline-dir", type=Path, default=HERE / "runs/random-context-v3")
    parser.add_argument("--port", type=int, default=8781)
    parser.add_argument("--explanations-run-dir", type=Path, default=HERE / "runs/luna-explanations-v1")
    args = parser.parse_args()
    snapshot(args.run_dir, args.baseline_dir)
    server = make_server(args.run_dir, args.baseline_dir, args.port, args.explanations_run_dir)
    print(f"http://127.0.0.1:{server.server_port}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
