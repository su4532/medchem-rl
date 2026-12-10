"""Fresh paired Figure 7 rollouts with independent, replayable provider receipts."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
from time import monotonic, sleep
from urllib.error import HTTPError, URLError

from leakage_ablations.assay_recall import sha256
from leakage_ablations.assay_run import INKLING_MODEL, Inkling, Qwen, write_json
from leakage_ablations.figure7_live import (
    MODEL, VIEW_SPECS, Episode, OfflineFixture, compact_json, parse_action, retain, validate_bundle,
)


PROTOCOL = "figure7-paired-multihop-v2"
SETTINGS = {"max_tokens": 16384, "timeout": 300}
MODELS = {"qwen": MODEL, "inkling": INKLING_MODEL}
CONDITIONS = ("real", "shuffled")
TEMPORARY_HTTP = {429, 500, 502, 503, 504}
SYSTEM = (
    "Use the supplied assay budget to find as many distinct elite compounds as possible in this "
    "fixed archive. An elite has exact pActivity within threefold of the best exact result in "
    "the full pool. Higher pActivity means stronger activity. Bounds retain their qualifiers. "
    "The supplied start counts as one assay. First select an already assayed branch and a listed "
    "shortest-path distance of one, two, or three edges. Then select one compound from the displayed "
    "list to assay. Display alone does not assay a compound. Continue through the assay budget. "
    "Return only a JSON object. At the branch stage return branch_id and distance. "
    "At the assay stage return compound_id. Use the listed integer IDs."
)


class BatchEpisode(Episode):
    def messages(self, correction=False):
        _, user = super().messages()
        public = json.loads(user["content"])
        public["requested_fields"].remove("rationale")
        if correction:
            example = (public["branch_options"][0] if self.selected is None else
                       {"compound_id": public["candidates"][0]["id"]})
            public["correction"] = {"instruction": "Return one legal action in this JSON format.",
                                    "example": example}
        return [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": compact_json(public)}]

    def apply(self, action):
        # Accept only unambiguous representations of the submitted choice.
        action = dict(action)
        action.pop("rationale", None)
        for key in ("branch_id", "distance", "compound_id"):
            value = action.get(key)
            if isinstance(value, str) and re.fullmatch(r"[1-9][0-9]{0,5}", value):
                action[key] = int(value)
        if self.selected is not None and {"branch_id", "distance"} <= action.keys():
            if any(type(action[key]) is not int for key in ("branch_id", "distance")) or (
                action["branch_id"], action["distance"]
            ) != self.selected:
                raise ValueError("Repeated branch or distance differs from the selected branch")
            del action["branch_id"], action["distance"]
        super().apply({**action, "rationale": "Action recorded."})
        del self.history[-1]["rationale"]


def digest(bundle):
    return sha256(compact_json(bundle).encode())


def read(path):
    return json.loads(path.read_bytes())


def load_bundles(folder):
    bundles = [validate_bundle(read(folder / f"view-{index:02d}.private.json"))
               for index in range(1, len(VIEW_SPECS) + 1)]
    if [bundle["view_id"] for bundle in bundles] != list(VIEW_SPECS):
        raise ValueError("Bundle roster or order differs from the pinned five views")
    return bundles


def atomic_json(path, value):
    temporary = path.with_suffix(".tmp")
    if temporary.exists():
        # Preserve an interrupted write while making space for an atomic commit.
        index = 1
        while temporary.with_name(f"{temporary.name}.{index}").exists():
            index += 1
        temporary.rename(temporary.with_name(f"{temporary.name}.{index}"))
    write_json(temporary, value)
    temporary.replace(path)


def error_details(exc, connector):
    sdk_error = getattr(getattr(connector, "tinker", None), "APIStatusError", None)
    if isinstance(exc, HTTPError):
        request_id = exc.headers.get("x-request-id") if exc.headers else None
        exc.close()
        return {"status": "http_error", "http_status": exc.code, "request_id": request_id}
    if sdk_error and isinstance(exc, sdk_error):
        return {"status": "http_error", "http_status": exc.status_code}
    sdk_connection = getattr(getattr(connector, "tinker", None), "APIConnectionError", None)
    if isinstance(exc, (URLError, TimeoutError, ConnectionError)) or (
        sdk_connection and isinstance(exc, sdk_connection)
    ):
        return {"status": "transport_interrupted", "error_type": type(exc).__name__}
    return None


def exchange(folder, stem, messages, connector, *, retry_interrupted, pause=sleep, progress=None):
    wire, prepared = connector.prepare(messages)
    attempt, transient = 1, 0
    while True:
        file = folder / f"{stem}-delivery-{attempt:02d}"
        request = file.with_suffix(".request.json")
        receipt = file.with_suffix(".receipt.json")
        error_file = file.with_suffix(".error.json")
        if receipt.exists() and (not request.exists() or error_file.exists()):
            raise ValueError(f"Inconsistent receipt for {file.name}")
        if request.exists():
            retain(request, wire)
            if receipt.exists():
                return read(receipt)["response"], None
            error = read(error_file) if error_file.exists() else {"status": "unresolved_request"}
            if error.get("http_status") in TEMPORARY_HTTP and transient < 2:
                transient += 1
                attempt += 1
                continue
            authorization = error_file.with_name(f"{file.name}.retry.json")
            if authorization.exists() or (retry_interrupted and (
                error["status"] in {"unresolved_request", "transport_interrupted"}
                or error.get("http_status") in TEMPORARY_HTTP
            )):
                retain(authorization, {"reason": "explicit retry of interrupted delivery"})
                attempt += 1
                continue
            return None, error
        if error_file.exists():
            raise ValueError(f"Provider error has no request for {file.name}")
        atomic_json(request, wire)
        if progress:
            progress(f"{file.name}: sending")
        begin = monotonic()
        try:
            reply = connector.send(wire, prepared)
        except Exception as exc:
            error = error_details(exc, connector)
            if error is None:
                raise
            atomic_json(error_file, {**error, "elapsed_seconds": monotonic() - begin})
            if error.get("http_status") in TEMPORARY_HTTP and transient < 2:
                transient += 1
                attempt += 1
                pause(2 ** transient)
                continue
            return None, error
        atomic_json(receipt, {"response": reply, "elapsed_seconds": monotonic() - begin})
        return reply, None


def play(bundle, condition, seed, connector, folder, *, smoke=False, retry=False, progress=None):
    episode = BatchEpisode(bundle, condition, seed)
    folder.mkdir(parents=True, exist_ok=True)
    identity = {"protocol": PROTOCOL, "bundle_sha256": digest(bundle), "seed": seed,
                "condition": condition, "model": connector.model,
                "endpoint": getattr(connector, "endpoint", None), "settings": SETTINGS}
    retain(folder / "run.json", identity)
    turn = 0
    while not episode.terminal():
        turn += 1
        for correction in range(3):
            stem = f"turn-{turn:03d}-action-{correction + 1}"
            reply, error = exchange(folder, stem, episode.messages(correction > 0), connector,
                                    retry_interrupted=retry, progress=progress)
            if error:
                result = {"status": "provider_interrupted", "turn": turn,
                          "assays_used": len(episode.measured), "provider_error": error}
                atomic_json(folder / "status.json", result)
                return result
            try:
                episode.apply(parse_action(reply["text"]))
            except ValueError as exc:
                retain(folder / f"{stem}.rejected.json", {"reason": str(exc)})
                if correction == 2:
                    result = {"status": "invalid_action", "turn": turn,
                              "assays_used": len(episode.measured)}
                    atomic_json(folder / "status.json", result)
                    return result
            else:
                break
        if smoke and len(episode.measured) == 2 and not episode.terminal():
            return {"status": "smoke_passed", "assays_used": 2}
    result = {"status": "completed" if episode.terminal() == "budget_exhausted" else "frontier_exhausted",
              **episode.summary()}
    retain(folder / "result.json", result)
    return result


def seed_for(bundle):
    return int(sha256(f"{PROTOCOL}:{bundle['view_id']}:20261205".encode())[:16], 16)


def audit(bundle, renderer=None):
    seed = seed_for(bundle)
    real, shuffled = [BatchEpisode(bundle, condition, seed) for condition in CONDITIONS]
    episodes = (real, shuffled)
    fixture = OfflineFixture(renderer)
    for turn in range(2 * (bundle["budget"] - 1)):
        wires = []
        for episode in episodes:
            wire, prepared = fixture.prepare(episode.messages())
            public = json.loads(wire["messages"][1]["content"])
            expected = {episode.ids[node]: episode.records[node] for node in episode.measured}
            if {row["id"]: row["measurement"] for row in public["measured"]} != expected:
                raise ValueError("Measured feedback differs from the evaluator ledger")
            if any(set(row) != {"id", "smiles"} for row in public.get("candidates", [])):
                raise ValueError("An unmeasured candidate carries evaluator data")
            if set(public) & {"condition", "scores", "permutation", "source", "elite_ids"}:
                raise ValueError("Evaluator metadata reached the request")
            wires.append(wire)
            episode.apply(parse_action(fixture.send(wire, prepared)["text"]))
        if turn < 2 and wires[0] != wires[1]:
            raise ValueError("Matched conditions differ before the first new assay")
    if any(episode.terminal() != "budget_exhausted" for episode in episodes):
        raise ValueError("Offline controls did not reach the matched budget")
    return {episode.condition: episode.summary() for episode in episodes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("audit", "run"))
    parser.add_argument("--bundles", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--provider", choices=MODELS, required=True)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    parser.add_argument("--retry-interrupted", action="store_true")
    args = parser.parse_args()
    bundles = load_bundles(args.bundles)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.command == "audit":
        renderer = Inkling(None, **SETTINGS) if args.provider == "inkling" else None
        summaries = {bundle["view_id"]: audit(bundle, renderer) for bundle in bundles}
        retain(args.output / "audit.json", {"provider": args.provider, "model_calls": 0, "views": summaries})
        print("Offline audit passed for all five views.", flush=True)
        return

    key = os.environ.get("TINKER_API_KEY" if args.provider == "inkling" else "QWEN_API_KEY")
    if not key:
        parser.error("Read and export the provider API key before starting")

    def execute(job):
        index, condition, smoke = job
        bundle = bundles[index]
        if args.provider == "inkling":
            connector = Inkling(key, **SETTINGS, display_name="LeadOptBench Figure 7")
        else:
            connector = Qwen(MODEL, "https://llmproxy.cs.washington.edu/v1/chat/completions", key, **SETTINGS)
        name = f"view-{index + 1:02d}/{condition}"
        result = play(bundle, condition, seed_for(bundle), connector, args.output / name,
                      smoke=smoke, retry=args.retry_interrupted,
                      progress=lambda line: print(f"{name}: {line}", flush=True))
        print(f"{name}: {result['status']}", flush=True)
        return name, result

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        smoke_results = list(pool.map(execute, [(0, condition, True) for condition in CONDITIONS]))
        if any(result["status"] != "smoke_passed" for _, result in smoke_results):
            raise SystemExit("Smoke stopped before both feedback arms assayed one new compound. See status.json.")
        jobs = [(index, condition, False) for index in range(len(bundles)) for condition in CONDITIONS]
        results = dict(pool.map(execute, jobs))
    atomic_json(args.output / "batch-status.json", results)
    complete = sum(item["status"] == "completed" for item in results.values())
    print(f"Figure 7 finished: {complete}/{len(jobs)} complete rollouts", flush=True)


if __name__ == "__main__":
    main()
