"""Run a bounded campaign-recognition pilot through existing ChatGPT sign-in."""
from __future__ import annotations

import argparse
import concurrent.futures
import fcntl
import hashlib
import json
from pathlib import Path
import random
import subprocess
import time

import campaign_recognition as cr
import frontier_codex as transport
from run import digest, save

MODEL = "gpt-6-astra"
EFFORT = "high"
SEED = "endpoint-pilot:20261111:"


def configure():
    transport.MODELS = (MODEL,)
    transport.ARMS = [("astra-high", MODEL, EFFORT)]


def check_subscription(runtime):
    config = json.loads((runtime / "settings.json").read_text())
    if config.get("forced_login_method") != "chatgpt" or config.get("model_provider") != "openai":
        raise ValueError("Subscription-only runtime required")
    audit = json.loads((runtime / "isolation-audit.json").read_text())
    if audit["runtime"] != transport.identity(runtime) or len(audit["arms"]) != 1:
        raise ValueError("Stale runtime isolation audit")
    arm = audit["arms"][0]
    if (arm["model"], arm["effort"], arm["offered_tool_count"]) != (MODEL, EFFORT, 0):
        raise ValueError("Unexpected model or tools")
    login = subprocess.run([transport.executable(runtime), "login", "status"],
        capture_output=True, text=True, env=transport.clean_env())
    if login.returncode or "Logged in using ChatGPT" not in login.stdout + login.stderr:
        raise ValueError("ChatGPT sign-in required; API fallback disabled")


def prepare(probes, root, binary, count):
    if count < 1:
        raise ValueError("Positive campaign count required")
    protocol = json.loads((probes / "protocol.json").read_text())
    mapping = json.loads((probes / "private/campaign-map.json").read_text())
    if digest(probes / "private/campaign-map.json") != protocol["private_map_sha256"]:
        raise ValueError("Campaign map changed")
    selected = sorted(mapping, key=lambda k: hashlib.sha256(
        (SEED + mapping[k]["provenance_group"]).encode()).hexdigest())[:count]
    if len(selected) != count or len({mapping[k]["provenance_group"] for k in selected}) != count:
        raise ValueError("Not enough distinct source groups")
    root.mkdir(parents=True, exist_ok=False)
    jobs = [(p, a) for p in selected for a in cr.ARMS]
    random.Random(SEED).shuffle(jobs)
    pins = {}
    for p, a in jobs:
        path = probes / "public" / p / (a + ".json")
        expected = protocol["public_pins"][str(path.relative_to(probes))]
        if digest(path) != expected:
            raise ValueError("Probe changed")
        pins[str(path)] = expected
    configure()
    transport.setup(root / "runtime", binary=binary)
    cfg = dict(protocol="campaign-endpoint-subscription-pilot-v1", model=MODEL, effort=EFFORT,
        subscription_only=True, model_calls_planned=len(jobs), campaign_ids=selected, jobs=jobs,
        selection="First source groups by SHA256 of endpoint-pilot:20261111: plus provenance group; no outcome selection.",
        probes_root=str(probes), protocol_sha256=digest(probes / "protocol.json"), public_pins=pins,
        runtime=transport.identity(root / "runtime"),
        code_pins={str(p): digest(p) for p in (Path(__file__).resolve(), Path(cr.__file__).resolve(),
            Path(transport.__file__).resolve(), Path(__file__).with_name("codex_client.py"))},
        reference_status="Endpoints not independently adjudicated before inference. Exploratory identification only; no recall accuracy estimate.",
        transport_retries="Existing transport permits at most three attempts, only for incomplete transport failures; no resampling completed answers.")
    save(root / "run.json", cfg)
    return cfg


def one(root, probes, pid, arm):
    if (root / "STOP_REQUESTED").exists():
        return {"probe_id": pid, "arm": arm, "status": "stopped_before_call"}
    public = json.loads((probes / "public" / pid / (arm + ".json")).read_text())
    request = dict(model=MODEL, instructions=public["instructions"],
        input=[dict(role="user", content=json.dumps(public["input"], ensure_ascii=False))],
        tools=[], tool_choice="none", store=False, reasoning={"effort": EFFORT},
        text={"format": dict(type="json_schema", name="campaign_endpoint", strict=True, schema=public["response_schema"])})
    directory = root / "calls" / pid / arm
    directory.mkdir(parents=True, exist_ok=True)
    request_path = directory / "request.json"
    if request_path.exists() and json.loads(request_path.read_text()) != request:
        raise ValueError("Saved request changed")
    save(request_path, request)
    response = transport.call(root / "runtime", request, directory / "call")
    texts = [c["text"] for m in response["response"]["output"] if m["type"] == "message"
             for c in m["content"] if c["type"] == "output_text"]
    if len(texts) != 1:
        raise ValueError("Expected one answer")
    answer = json.loads(texts[0])
    cr.validate_answer(answer)
    path = root / "responses" / pid / (arm + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    save(path, answer)
    result = dict(probe_id=pid, arm=arm, status="completed", answer=answer,
        usage=response["response"].get("usage"), transport=response["transport"], response_sha256=digest(path))
    save(directory / "result.json", result)
    return result


def run(root, workers):
    configure()
    cfg = json.loads((root / "run.json").read_text())
    for name, expected in {**cfg["public_pins"], **cfg["code_pins"]}.items():
        if digest(name) != expected:
            raise ValueError("Frozen input or code changed: " + name)
    if transport.identity(root / "runtime") != cfg["runtime"]:
        raise ValueError("Runtime changed")
    check_subscription(root / "runtime")
    with (root / "runner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        started = time.time()
        results = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(one, root, Path(cfg["probes_root"]), p, a): (p, a) for p, a in cfg["jobs"]}
            for future in concurrent.futures.as_completed(futures):
                pid, arm = futures[future]
                try:
                    result = future.result()
                except Exception as exc:
                    (root / "STOP_REQUESTED").touch()
                    result = {"probe_id": pid, "arm": arm, "status": "error", "error": repr(exc)}
                results.append(result)
                save(root / "progress.json", {"finished": len(results), "planned": len(futures), "results": results})
                print(json.dumps({"probe_id": pid, "arm": arm, "status": result["status"], "finished": len(results)}), flush=True)
        save(root / "completion.json", {"status": "completed" if all(r["status"] == "completed" for r in results) else "incomplete",
            "elapsed_seconds": time.time() - started, "model_calls_planned": len(futures),
            "completed_answers": sum(r["status"] == "completed" for r in results), "subscription_only": True,
            "runtime": cfg["runtime"], "results": results})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--probes", required=True, type=Path)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--binary", required=True, type=Path)
    p.add_argument("--campaigns", type=int, default=3)
    r = sub.add_parser("run")
    r.add_argument("--root", required=True, type=Path)
    r.add_argument("--workers", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    if args.command == "prepare":
        cfg = prepare(args.probes.resolve(), args.root.resolve(), args.binary.resolve(), args.campaigns)
        print(json.dumps({"campaign_ids": cfg["campaign_ids"], "planned_calls": cfg["model_calls_planned"], "subscription_only": True}))
    else:
        run(args.root.resolve(), args.workers)


if __name__ == "__main__":
    main()
