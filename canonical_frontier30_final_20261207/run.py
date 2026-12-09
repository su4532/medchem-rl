"""Run a frozen single-hop arm in seed order, with durable per-decision receipts."""
import argparse
import asyncio
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from panel import (
    ARMS, OUT, PREVIEW, REPO, RUN_ID, SEEDS, check_context_holds, digest,
    load_pool, plan, read, save, source_hashes,
)

DISK_HEADROOM = 4 * 1024 ** 3
FREE_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
PRICE_URL = "https://tinker-docs.thinkingmachines.ai/tinker/models.json"
WORKER_CONFIG = {
    "model": FREE_MODEL, "effort": 0.2, "max_sequence_tokens": 65536,
    "max_new_tokens": 16384, "temperature": 1.0, "top_p": 1.0, "top_k": -1,
    "sample_timeout_seconds": 1800,
    "worker_versions": {"tinker": "0.40.1", "tml-renderers": "0.5.0", "torch": "2.15.0", "numpy": "2.4.6"},
}
SECRET_FREE_FIELDS = ("AGENTS.md", "<environment_context>", "id_key", "elite_count", "assay_budget_percent")


def key(seed, arm, eid):
    return OUT / "episodes" / f"seed-{seed}" / arm / eid


def complete(seed, arm, eid):
    result = key(seed, arm, eid) / "result.private.json"
    return result.is_file() and read(result)["status"] == "complete"


def cohort(plan, seed):
    for earlier in range(1, seed):
        if any(not complete(earlier, arm, eid) for arm in ARMS
               for eid in plan["familiar_first"] + plan["remaining_canonical"]):
            raise ValueError(f"Seed {earlier} is incomplete")
    if any(not complete(seed, arm, eid) for arm in ARMS for eid in plan["familiar_first"]):
        return "familiar", plan["familiar_first"]
    return "canonical", plan["remaining_canonical"]


def inputs(eid):
    path = OUT / "inputs" / eid / "row.private.json"
    row = read(path)
    return row, load_pool(row["path"], row["sha256"])


def input_audited(arm, eid, expected_hash, sources):
    receipt = OUT / "offline-audit" / arm / eid / "audit.json"
    row = OUT / "inputs" / eid / "row.private.json"
    if not receipt.is_file() or not row.is_file():
        return False
    check = read(receipt)
    return (check["status"] == "PASS" and check["sources"] == sources
            and check["input"] == expected_hash == digest(row))


def verify_history(ep, turns, result):
    import math
    from environment import InvalidAction, parse

    for turn in turns:
        call_path, response = turn
        evidence = read(call_path / "receipt.json")
        for name in ("request.json", "response.json"):
            if digest(call_path / name) != evidence[name]:
                raise ValueError("Changed call evidence")
        if response["ended_with_eos"]:
            attempt = response.get("text", "")
            try:
                action = parse(attempt)
                selected = ep.to_node.get(action.get("compound_id"))
                before = set(ep.measured)
                if selected not in before and any(
                    (edge["source"] == selected and edge["target"] in before) or
                    (edge["target"] == selected and edge["source"] in before) for edge in ep.data["edges"]
                ):
                    ep.step(action)
            except InvalidAction:
                pass
    exact = {n["id"]: n["measurement"]["p_activity"] for n in ep.data["nodes"]
             if n["measurement"].get("relation", "=") == "=" and n["measurement"].get("p_activity") is not None}
    threshold = max(exact.values()) - math.log10(3)
    elite = {n for n, value in exact.items() if value >= threshold - 1e-10}
    assert list(ep.measured) == result["measured_compound_ids"]
    assert len(ep.measured) <= ep.row["total_budget"]
    assert len(ep.measured) == len(set(ep.measured))
    assert result["elite_recovered"] == len(elite.intersection(ep.measured))
    assert result["elite_count"] == len(elite)


class Backend:
    def __init__(self, arm, mock):
        self.arm = arm
        self.mock = mock
        self.runtime = OUT / "runtime" / arm

    async def __aenter__(self):
        self.runtime.mkdir(parents=True, exist_ok=True)
        if self.arm == "inkling":
            if not self.mock:
                with subprocess.Popen(
                    ["/usr/bin/curl", "-fsSL", "--max-time", "25", PRICE_URL],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                ) as process:
                    raw, _ = process.communicate()
                    if process.returncode != 0:
                        raise RuntimeError("Current Inkling pricing check failed")
                route = next(r for r in json.loads(raw) if r["tinker_id"] == FREE_MODEL)
                if any(float(route[k].replace("$", "")) != 0 for k in ("prefill", "cached_prefill", "sample")):
                    raise RuntimeError("Free Inkling pricing check failed")
                save(self.runtime / "pricing.json", route)
                from run_inkling import PublicWorker
                worker_path = PREVIEW / "source/inkling/worker.py"
                runtime = self.runtime

                class SamplingWorker(PublicWorker):
                    async def start(self):
                        empty = runtime / "empty"
                        empty.mkdir(exist_ok=True)
                        self.log = (runtime / "worker.log").open("a")
                        self.process = await asyncio.create_subprocess_exec(
                            sys.executable, "-B", str(worker_path), cwd=empty,
                            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                            stderr=self.log, limit=32 * 1024 * 1024,
                        )
                        self.reader_task = asyncio.create_task(self.reader())

                self.worker = SamplingWorker(WORKER_CONFIG)
                await self.worker.start()
                try:
                    details = await self.worker.call({"initialize_only": True})
                    save(self.runtime / "sampling-session.json", details)
                except BaseException:
                    await self.worker.close()
                    raise
        else:
            from transport import prepare_runtime
            prepare_runtime(self.runtime)
        return self

    async def __aexit__(self, *_):
        if hasattr(self, "worker"):
            await self.worker.close()

    def request(self, ep, feedback, seed, eid, turn):
        if self.arm == "inkling":
            from run_inkling import messages
            model_seed = int.from_bytes(
                hashlib.sha256(f"{RUN_ID}:{seed}:{eid}:{turn}".encode()).digest()[:8], "big"
            ) % (2**31 - 1)
            return {"messages": messages(ep, feedback), "seed": model_seed}
        return {"input": ep.observation(feedback)}

    async def send(self, directory, request):
        if self.arm != "inkling":
            from transport import call
            response = await call(self.runtime, directory / "provider", request["input"], mock=self.mock)
            return dict(response, ended_with_eos=True)
        if self.mock:
            from worker import encode
            renderer, prompt, _ = encode(request["messages"], WORKER_CONFIG)
            tokens = prompt.to_ints()
            return {"decoded": renderer.tokenizer.decode(tokens), "input_tokens": len(tokens)}
        return await self.worker.call(request)


async def audit(backend, eid):
    from environment import Episode

    row, data = inputs(eid)
    ep = Episode(row, data)
    folder = OUT / "offline-audit" / backend.arm / eid
    for step in range(2):
        directory = folder / str(step)
        request = backend.request(ep, [], 1, eid, step)
        response = await backend.send(directory, request)
        if backend.arm == "inkling":
            assert all(isinstance(json.loads(msg["content"]), dict) for msg in request["messages"]
                       if msg["role"] == "user")
            raw = response["decoded"]
        else:
            wire = read(directory / "provider/upstream-wire-request.json")
            assert not wire.get("tools") and not wire.get("previous_response_id")
            msgs = [m for m in wire["input"] if m["type"] == "message" and m["role"] == "user"]
            assert all(isinstance(json.loads(item["content"][0]["text"]), dict) for item in msgs)
            raw = json.dumps(wire)
        assert all(term not in raw for term in SECRET_FREE_FIELDS)
        save(directory / "request.json", request, immutable=True)
        save(directory / "response.json", response, immutable=True)
        ep.step({"action": "assay", "compound_id": ep.observation()["available_choices"][0]["compound_id"],
                 "rationale": "Measure an untested legal neighbor."})
    save(folder / "audit.json", {
        "status": "PASS", "live_calls": 0, "steps": 2, "sources": source_hashes(backend.arm),
        "input": digest(OUT / "inputs" / eid / "row.private.json"),
    }, immutable=True)


async def episode(backend, seed, eid):
    from environment import Episode, InvalidAction, parse

    row, data = inputs(eid)
    directory = key(seed, backend.arm, eid)
    directory.mkdir(parents=True, exist_ok=True)
    ep = Episode(row, data)
    feedback, turns = [], []
    while not ep.terminal:
        turn = len(turns)
        if turn >= 3 * row["additional_budget"]:
            raise RuntimeError("Allowance for corrections was exceeded")
        path = directory / f"turn-{turn:04d}"
        request = backend.request(ep, feedback, seed, eid, turn)
        receipt = path / "receipt.json"
        pending = path / "pending.json"
        if receipt.exists():
            evidence = read(receipt)
            if request != read(path / "request.json") or any(
                digest(path / name) != evidence[name] for name in ("request.json", "response.json")
            ):
                raise ValueError("Committed decision evidence changed")
            response = read(path / "response.json")
        else:
            if pending.exists():
                raise RuntimeError("Pending call needs evidence review before resubmission")
            if shutil.disk_usage(OUT).free < DISK_HEADROOM:
                raise RuntimeError("Shared benchmark storage has less than 4 GiB free")
            save(path / "request.json", request, immutable=True)
            save(pending, {"started": time.time()})
            response = await backend.send(path, request)
            save(path / "response.json", response, immutable=True)
            save(receipt, {name: digest(path / name) for name in ("request.json", "response.json")}, immutable=True)
            pending.unlink()
        if not response["ended_with_eos"]:
            ep.ending = "output_limit"
        else:
            try:
                if response.get("parse_error"):
                    raise InvalidAction(response["parse_error"])
                ep.step(parse(response["text"]))
                feedback = []
            except InvalidAction as exc:
                feedback.append({"error": str(exc), "remaining_corrections": 2 - len(feedback)})
                if len(feedback) == 3:
                    ep.ending = "protocol_failure"
        turns.append((path, response))
        save(path / "transition.private.json", {
            "measured_compound_ids": ep.measured, "ending": ep.terminal, "feedback": feedback,
        }, immutable=True)
        save(directory / "progress.json", {"calls": len(turns), "measurements": len(ep.measured),
                                           "total_measurements": row["total_budget"]})
    result = dict(ep.score(), status="complete", arm=backend.arm, seed=seed, environment_id=eid,
                  measured_compound_ids=ep.measured, calls=len(turns))
    verify_history(Episode(row, data), turns, result)
    save(directory / "result.private.json", result, immutable=True)


def launch_state(arm, seed, status, **fields):
    save(OUT / "status" / f"seed-{seed}-{arm}.json",
         dict(arm=arm, seed=seed, status=status, time=time.time(), pid=os.getpid(), **fields))


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("command", choices=("audit", "run"))
    parser.add_argument("--seed", type=int, default=1, choices=SEEDS)
    parser.add_argument("--environment", action="append", help="Audit a selected retained environment")
    args = parser.parse_args()
    value = plan()
    if args.command == "run":
        if args.environment:
            parser.error("--environment is only available for offline audits")
        check_context_holds(value)
    source = PREVIEW / "source" / args.arm
    sys.path.insert(0, str(source))
    if args.arm == "inkling":
        import importlib.util
        spec = importlib.util.spec_from_file_location("run_inkling", source / "run.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules["run_inkling"] = module
        spec.loader.exec_module(module)
    initial = Path(__file__).resolve().parent
    assert initial.parent == REPO
    (OUT / "locks").mkdir(parents=True, exist_ok=True)
    with (OUT / "locks" / args.arm).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.command == "audit":
            ids = list(dict.fromkeys(args.environment or value["canonical_included"]))
            if not set(ids) <= set(value["canonical_included"]):
                parser.error("Offline audits must use retained canonical environments")
            for eid in ids:
                if digest(OUT / "inputs" / eid / "row.private.json") != value["inputs"][eid]["input_sha256"]:
                    raise ValueError(f"Staged input changed: {eid}")
            async with Backend(args.arm, mock=True) as backend:
                for eid in ids:
                    await audit(backend, eid)
            return
        phase, ids = cohort(value, args.seed)
        pending = [eid for eid in ids if not complete(args.seed, args.arm, eid)]
        ready = pending
        if not ready:
            launch_state(args.arm, args.seed, "waiting", phase=phase, pending=len(pending), ready=0)
            return
        sources = source_hashes(args.arm)
        for eid in ready:
            if not input_audited(args.arm, eid, value["inputs"][eid]["input_sha256"], sources):
                raise ValueError(f"{args.arm} requires an offline audit for {eid}")
        if shutil.disk_usage(OUT).free < DISK_HEADROOM:
            launch_state(args.arm, args.seed, "storage_hold", phase=phase, pending=len(pending), ready=len(ready))
            return
        launch_state(args.arm, args.seed, "starting", phase=phase, pending=len(pending), ready=len(ready))
        results = []
        try:
            async with Backend(args.arm, mock=False) as backend:
                launch_state(args.arm, args.seed, "running", phase=phase, pending=len(pending), ready=len(ready))
                slots = asyncio.Semaphore(64 if args.arm == "inkling" else 8)

                async def run_one(eid):
                    async with slots:
                        await episode(backend, args.seed, eid)

                results = await asyncio.gather(*(run_one(eid) for eid in ready), return_exceptions=True)
        except Exception as exc:
            launch_state(args.arm, args.seed, "provider_hold", error=str(exc))
            raise
        failures = {eid: str(value) for eid, value in zip(ready, results, strict=True) if value is not None}
        finished = sum(complete(args.seed, args.arm, eid) for eid in ids)
        launch_state(args.arm, args.seed, "interrupted" if failures else ("complete" if finished == len(ids) else "waiting"),
                     phase=phase, completed=finished, expected=len(ids), failures=failures)


if __name__ == "__main__":
    asyncio.run(main())
