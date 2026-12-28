"""Measure multi-elite rollout frequency for base Inkling with six assays left."""
import argparse
import asyncio
from collections import Counter
import fcntl
import json
from pathlib import Path
import shutil
import statistics
import sys
import time

import tinker

ROOT = Path(__file__).resolve().parent
REF = ROOT.parent / "rl_rorgamma_three_assay_dense_20261209"
sys.path.insert(0, str(REF / "source"))

from common import observation, read
from environment import Episode, digest, save
from prepare import elite_nodes
from provider import Backend, FREE_MODEL, render

OUT = ROOT / "results"
ASSAYS = 6
REPEATS = 16


def update_status(phase, **details):
    save(OUT/"progress.json", dict(phase=phase, at=time.time(), **details))
    print(json.dumps(dict(phase=phase, **details)), flush=True)


class Meter:
    path = OUT/"usage.json"

    def __init__(self, c):
        self.c = c
        self.counts = read(self.path) if self.path.exists() else dict(calls=0, output_tokens=0)

    def check(self):
        if shutil.disk_usage(ROOT).free < 512 * 1024**2:
            raise RuntimeError("Insufficient local disk headroom")

    async def wait(self, future):
        return await asyncio.wait_for(future, timeout=self.c["operation_timeout_seconds"])

    def reserve(self, tokens):
        self.check()
        self.counts["calls"] += 1
        save(self.path, self.counts)

    def settle(self, reserved, used):
        self.counts["output_tokens"] += used
        save(self.path, self.counts)


def best_elite_only_suffix(ep, missing):
    """Find the longest all-elite path up to the six-assay budget."""
    def find(frontier, remaining, length):
        if length == 0:
            return ()
        for node in sorted(frontier & remaining, key=ep.to_id.get):
            tail = find(frontier | ep.adj[node], remaining - {node}, length-1)
            if tail is not None:
                return (node, *tail)
        return None
    for size in range(min(len(missing), ASSAYS), 0, -1):
        witness = find(set(ep.frontier()), missing, size)
        if witness is not None:
            return witness
    return ()


def prepare():
    for rel, expected in read(REF/"frozen-hashes.json").items():
        if digest(REF/rel) != expected:
            raise RuntimeError(f"Frozen parent input changed: {rel}")
    c = read(REF/"configuration.json")
    assert c["model"] == FREE_MODEL
    scenarios = read(REF/"private/histories.json")
    row = read(REF/"private/row.json")
    graph = read(REF/"private/environment.json")
    base_path = REF/"results/evaluation/update-00/summary.json"
    base = read(base_path)
    c["display_name"] = "RORgamma six-assay base Inkling pilot"
    backend = Backend(c, Meter(c))
    paired = tuple(c["eval_seeds"])
    fresh = tuple(range(847660000, 847660000 + REPEATS-len(paired)))
    seeds = paired + fresh
    rows, feasibility = {}, {}
    for label, case in scenarios.items():
        current = dict(row, prefix_actions=case["actions"], total_budget=len(case["actions"])+1+ASSAYS)
        episode = Episode(current, graph)
        obs = observation(episode, (), c["contract"])
        assert obs["measurements_remaining"] == ASSAYS and len(obs["available_choices"]) == case["frontier"]
        assert all(set(option) == {"compound_id","smiles"} for option in obs["available_choices"])
        assert "assayed_protein" in obs["assay_context"] and episode.score()["new_elites"] == 0
        messages, prompt, _ = render(backend.renderer, obs, c)
        missing = elite_nodes(episode) - set(episode.measured)
        witness = best_elite_only_suffix(episode, missing)
        assert len(witness) >= 3
        for node in witness:
            episode.step(dict(action="assay", compound_id=episode.to_id[node], rationale="Verify an available assay."))
        assert episode.score()["new_elites"] == len(witness)
        rows[label] = current
        feasibility[label] = dict(split=case["split"], remaining_elites=len(missing),
            starting_elites=case["starting_elites"], legal_frontier=case["frontier"],
            legal_elite_only_witness=[episode.to_id[n] for n in witness],
            confirmed_recoverable=len(witness), prompt_tokens=prompt.length)
        save(OUT/"prepared-prompts"/f"{label}.json",dict(messages=messages, input_ids=prompt.to_ints()))
    plan = dict(assays=ASSAYS, paired_seeds=paired, fresh_seeds=fresh, histories=feasibility,
                frozen_parent_manifest=digest(REF/"frozen-hashes.json"), frozen_baseline_sha256=digest(base_path),
                pilot_sha256=digest(__file__), config=c, concurrency=c["group_size"])
    plan_path=OUT/"plan.json"
    if plan_path.exists() and read(plan_path) != json.loads(json.dumps(plan, ensure_ascii=False)):
        raise ValueError("Pilot plan changed after preparation")
    save(plan_path, plan)
    return backend, c, graph, rows, scenarios, seeds, paired, base


def score_lane(result, turns, history):
    rewards = result["immediate_rewards"]
    assert len(rewards) == result["new_assays"] <= ASSAYS
    assert result["new_elites"] == round(sum(rewards)*16)
    assert [t["immediate_reward"] for t in turns if t["assay_committed"]] == rewards
    assert all(x in (0,1/16) for x in rewards)
    cumulative = [round(sum(rewards[:n])*16) for n in range(1,ASSAYS+1)]
    return dict(history=history, seed=result["seed"], new_assays=result["new_assays"],
                new_elites=result["new_elites"], new_elites_by_assay=cumulative,
                starting_recall_percent=result["starting_elite_recall_percent"],
                final_recall_percent=result["elite_recall_percent"], termination=result["termination"])


def metrics(lanes):
    counts = Counter(x["new_elites"] for x in lanes)
    return dict(
        n=len(lanes), mean_new_elites=statistics.mean(x["new_elites"] for x in lanes),
        hits_by_count={str(k):counts[k] for k in range(ASSAYS+1)},
        at_least_two_by_assay=[sum(x["new_elites_by_assay"][i]>=2 for x in lanes) for i in range(ASSAYS)],
        mean_assays=statistics.mean(x["new_assays"] for x in lanes),
        starting_recall_percent=statistics.mean(x["starting_recall_percent"] for x in lanes),
        final_recall_percent=statistics.mean(x["final_recall_percent"] for x in lanes),
        terminations=dict(Counter(x["termination"] for x in lanes)))


def matched_report(base, lanes, paired, train):
    old = {(r["history"],r["seed"]):r for r in base["episodes"]}
    new = {(r["history"],r["seed"]):r for r in lanes if r["seed"] in paired}
    assert old.keys() == new.keys() and len(new) == len(paired)*4
    summary = {}
    for cohort, keys in [
        ("all", sorted(old)),
        ("training_histories", [k for k in sorted(old) if k[0] in train]),
        ("evaluation_only_history", [k for k in sorted(old) if k[0] not in train]),
    ]:
        diffs = [new[k]["new_elites"]-old[k]["new_elites"] for k in keys]
        summary[cohort] = dict(n=len(keys), three_assay_multi=sum(old[k]["new_elites"]>=2 for k in keys),
            six_assay_multi=sum(new[k]["new_elites"]>=2 for k in keys),
            three_assay_mean_new_elites=statistics.mean(old[k]["new_elites"] for k in keys),
            six_assay_mean_new_elites=statistics.mean(new[k]["new_elites"] for k in keys),
            paired_mean_delta_new_elites=statistics.mean(diffs),
            win_tie_loss=[sum(d>0 for d in diffs),sum(d==0 for d in diffs),sum(d<0 for d in diffs)])
    return summary


async def sample():
    backend, c, graph, rows, scenarios, seeds, paired, base = prepare()
    candidates = [(label,seed) for seed in seeds for label in rows]
    pending, lanes = [], []
    for label, seed in candidates:
        folder = OUT/"rollouts"/label/str(seed)
        if (folder/"summary.json").exists():
            previous = read(folder/"summary.json")
            assert previous["history"]==label and previous["seed"]==seed
            lanes.append(previous)
        else:
            pending.append((label, seed, folder))
    if pending:
        service=tinker.ServiceClient(display_name=c["display_name"])
        complete = False
        try:
            client = await backend.meter.wait(service.create_sampling_client(base_model=FREE_MODEL))
            sampler = backend.limit(client)
            active = asyncio.Semaphore(c["group_size"])
            update_status("sampling", completed=len(lanes), expected=len(candidates))

            async def one(label, seed, folder):
                async with active:
                    result, turns = await backend.episode(sampler, folder, seed, FREE_MODEL, rows[label], graph)
                    value = score_lane(result, turns, label)
                    save(folder/"summary.json", value)
                    lanes.append(value)
                    update_status("sampling", completed=len(lanes), expected=len(candidates))

            async with asyncio.TaskGroup() as tasks:
                for label,seed,folder in pending:
                    tasks.create_task(one(label, seed, folder))
            complete = True
        finally:
            await asyncio.wait_for(service.close("success" if complete else "errored"), timeout=30)

    lanes.sort(key=lambda a:(a["history"],a["seed"]))
    train = {label for label,v in scenarios.items() if v["split"]=="train"}
    main = [x for x in lanes if x["history"] in train]
    outcomes = dict(all=metrics(lanes),training_histories=metrics(main),
        evaluation_only_history=metrics([x for x in lanes if x["history"] not in train]),
        by_history={h:metrics([x for x in lanes if x["history"]==h]) for h in rows},
        fresh_seed_training_histories=metrics([x for x in main if x["seed"] not in paired]),
        matched_three_vs_six=matched_report(base,lanes,paired,train))
    assert len(lanes)==len(rows)*REPEATS
    save(OUT/"report.json", dict(status="complete", sample_assay_budget=ASSAYS,
        fifth_assay_interpretation="Counts at assay five come from episodes told they have six assays.",
        scope="Fixed same-pool RORγ histories; base-policy pilot with no optimizer updates.",
        outcomes=outcomes, episodes=lanes))
    update_status("complete", completed=len(lanes), expected=len(candidates))


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--preflight",action="store_true")
    args=p.parse_args()
    OUT.mkdir(exist_ok=True)
    with (OUT/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.preflight:
            prepare()
        else:
            asyncio.run(sample())
