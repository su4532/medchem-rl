"""Train base Inkling on three-assay RORγ suffixes with matched evaluations."""
import argparse
import asyncio
import fcntl
import json
import random
import shutil
import statistics
import time
from pathlib import Path

import tinker
from common import observation, read
from credit import turn_advantages
from environment import Episode, digest, save
from integration import update
from provider import Backend, render

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
TRAINING = OUT / "training"


def status(phase, **fields):
    progress = dict(phase=phase, at=time.time(), **fields)
    save(OUT / "progress.json", progress)
    print(json.dumps(progress), flush=True)


class Meter:
    def __init__(self, config):
        self.config = config
        self.path = OUT / "usage.json"
        self.state = read(self.path) if self.path.exists() else dict(sample_calls=0, completion_tokens=0, reserved_tokens=0)
        self.state["reserved_tokens"] = 0
        save(self.path, self.state)

    def check(self):
        if (ROOT / "STOP").exists():
            raise RuntimeError("Run stopped by request")
        if shutil.disk_usage(ROOT).free < 512 * 1024**2:
            raise RuntimeError("Insufficient local disk headroom")

    async def wait(self, operation):
        return await asyncio.wait_for(operation, timeout=self.config["operation_timeout_seconds"])

    def reserve(self, tokens):
        self.check()
        self.state["sample_calls"] += 1
        self.state["reserved_tokens"] += tokens
        save(self.path, self.state)

    def settle(self, reserved, used):
        self.state["reserved_tokens"] -= reserved
        self.state["completion_tokens"] += used
        save(self.path, self.state)


class Trainer(Backend):
    update = update


def prepare(backend, config):
    row = read(ROOT / "private/row.json")
    graph = read(ROOT / "private/environment.json")
    histories = read(ROOT / "private/histories.json")
    preflight = {}
    for label, history in histories.items():
        case = dict(row, prefix_actions=history["actions"], total_budget=len(history["actions"])+1+config["new_assays"])
        ep = Episode(case, graph)
        obs = observation(ep, (), config["contract"])
        assert obs["measurements_remaining"] == 3
        assert len(obs["available_choices"]) == history["frontier"]
        assert ep.score()["new_elites"] == ep.score()["new_assays"] == ep.score()["training_reward"] == 0
        assert "assayed_protein" in obs["assay_context"]
        assert not {"source", "background_activity", "context_limitation"} & obs["assay_context"].keys()
        messages, prompt, _ = render(backend.renderer, obs, config)
        save(OUT / "preflight" / f"{label}.json", dict(messages=messages, tokens=prompt.to_ints()))
        for pick in history["oracle_suffix"]:
            ep.step(dict(action="assay", compound_id=pick, rationale="Verify a legal assay."))
        assert ep.score()["new_elites"] == ep.score()["new_assays"] == 3
        assert ep.score()["training_reward"] == 3/16 and ep.terminal == "budget_exhausted"
        history["row"] = case
        preflight[label] = dict(split=history["split"], prompt_tokens=prompt.length, frontier=history["frontier"],
                                previous_elites=history["starting_elites"], oracle_new_elites=3)
    save(OUT/"preflight.json", preflight)
    return graph, histories


def metrics(results):
    return dict(rollouts=len(results), mean_new_elites=statistics.mean(r["new_elites"] for r in results),
                elite_recall_percent=statistics.mean(r["elite_recall_percent"] for r in results),
                any_new_elite=sum(r["new_elites"] > 0 for r in results),
                at_least_two_new_elites=sum(r["new_elites"] >= 2 for r in results),
                mean_new_assays=statistics.mean(r["new_assays"] for r in results),
                terminations={k:sum(r["termination"] == k for r in results) for k in sorted({r["termination"] for r in results})})


def pairing(baseline, current):
    def unpack(items):
        return {(a["history"], a["seed"]): a["new_elites"] for a in items}
    left, right = unpack(baseline), unpack(current)
    assert left.keys() == right.keys() and len(left) == len(baseline) == len(current)
    by_history = {h: [right[k]-left[k] for k in left if k[0] == h] for h, _ in left}
    rng = random.Random(847111)
    draws = sorted(statistics.mean(statistics.mean(rng.choices(d,k=len(d))) for d in by_history.values())
                   for _ in range(5000))
    delta = statistics.mean(statistics.mean(d) for d in by_history.values())
    return dict(delta_new_elites=delta, delta_elite_recall_pp=delta*100/16,
                bootstrap_95_interval_new_elites=[draws[124],draws[4874]],
                by_history_delta_new_elites={h:statistics.mean(d) for h,d in by_history.items()},
                caveat="Bootstrap resamples evaluation seeds within these fixed RORgamma histories.")


async def evaluate(backend, sampler, version, graph, histories, c, step):
    folder = OUT / "evaluation" / f"update-{step:02d}"
    summary = folder / "summary.json"
    if summary.exists():
        old = read(summary)
        assert old["checkpoint"] == version
        return old
    cases = {}
    all_scores = []
    for label, history in histories.items():
        status("evaluating", updates=step, history=label)
        seeds = c["eval_seeds"]
        scores, _ = await backend.batch(sampler, folder / label, seeds, version, history["row"], graph)
        cases[label] = dict(split=history["split"], **metrics(scores))
        all_scores.extend(dict(r, history=label) for r in scores)
    value = dict(updates=step, checkpoint=version, histories=cases, overall=metrics(all_scores), episodes=all_scores)
    if step:
        base = read(OUT / "evaluation/update-00/summary.json")
        value["paired_vs_base"] = pairing(base["episodes"], all_scores)
    save(summary, value)
    status("evaluation_complete", updates=step, **value["overall"])
    return value


async def run(mode):
    c = read(ROOT / "configuration.json")
    for rel, sha in read(ROOT / "frozen-hashes.json").items():
        if digest(ROOT / rel) != sha:
            raise RuntimeError(f"Frozen input changed: {rel}")
    meter = Meter(c)
    backend = Trainer(c, meter)
    graph, histories = prepare(backend, c)
    if mode == "preflight":
        return

    baseline_path = OUT / "evaluation/update-00/summary.json"
    if not baseline_path.exists():
        service = tinker.ServiceClient(display_name=c["display_name"] + " baseline")
        ok = False
        try:
            client = await meter.wait(service.create_sampling_client(base_model=c["model"]))
            await evaluate(backend, backend.limit(client), c["model"], graph, histories, c, 0)
            ok = True
        finally:
            await asyncio.wait_for(service.close("success" if ok else "errored"), timeout=30)
    if mode == "baseline":
        return

    progress_path = OUT / "training-state.json"
    progress = read(progress_path) if progress_path.exists() else dict(checkpoint=None, groups=0, updates=0)
    done_path = OUT / "report.json"
    if done_path.exists():
        return
    train_ids = [label for label, h in histories.items() if h["split"] == "train"]
    sampler = None
    ok = False
    try:
        status("opening_trainer", updates=progress["updates"])
        save(OUT/"provider-info.json", await backend.connect(progress["checkpoint"]))
        if progress["checkpoint"] is None:
            progress["checkpoint"] = await backend.save_state("three-assay-000")
            save(progress_path, progress)
        await backend.prune({progress["checkpoint"]}, final=True)
        for group in range(progress["groups"], c["max_groups"]+1):
            meter.check()
            version = progress["checkpoint"]
            if sampler is None:
                status("publishing_snapshot", updates=progress["updates"], groups=group)
                sampler = backend.limit(await meter.wait(backend.training.save_weights_and_get_sampling_client()))
            step = progress["updates"]
            if step in c["eval_checkpoints"] and step:
                await evaluate(backend, sampler, version, graph, histories, c, step)
            if step >= c["target_updates"] or group == c["max_groups"]:
                break

            label = train_ids[group % len(train_ids)]
            path = TRAINING / f"group-{group+1:03d}"
            seeds = range(c["training_seed_base"] + group*c["group_size"],
                          c["training_seed_base"] + (group+1)*c["group_size"])
            status("sampling", groups=group+1, updates=step, history=label)
            started = time.monotonic()
            scores, traces = await backend.batch(sampler, path, seeds, version, histories[label]["row"], graph)
            sampling_seconds = time.monotonic()-started
            advantages, audit = turn_advantages(scores,traces)
            save(path / "credit.json", audit)
            mixed = any(value != 0 for lane in advantages for value in lane)
            next_version = version
            if mixed:
                status("updating", groups=group+1, updates=step, history=label)
                await backend.update(traces, advantages, path)
                next_version = await backend.save_state(f"three-assay-{step+1:03d}")
                sampler = None
            per_group = dict(history=label, updates=step+int(mixed), nonzero_advantages=mixed, sampling_seconds=sampling_seconds,
                             scores=metrics(scores), elite_counts=[r["new_elites"] for r in scores])
            save(path / "metrics.json", per_group)
            progress.update(checkpoint=next_version, groups=group+1, updates=step+int(mixed))
            save(progress_path, progress)
            if mixed:
                await backend.prune({next_version}, final=True)
            status("committed", updates=progress["updates"], groups=progress["groups"], **per_group["scores"])
        trajectory = [read(p) for p in sorted((OUT/"evaluation").glob("update-*/summary.json"))]
        complete = progress["updates"] == c["target_updates"]
        save(done_path, dict(status="complete" if complete else "group_cap", progress=progress,
                             curve=[{k:v for k,v in row.items() if k!="episodes"} for row in trajectory],
                             scope="Fixed-history RORgamma overfit check with one training replicate."))
        status("complete" if complete else "group_cap", **progress)
        ok = True
    finally:
        await backend.close(ok)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("preflight","baseline","train"))
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    with (OUT/"run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            asyncio.run(run(args.mode))
        except BaseException as error:
            status("interrupted", error=type(error).__name__, reason=str(error))
            raise
