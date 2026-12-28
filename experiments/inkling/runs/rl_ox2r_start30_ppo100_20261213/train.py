"""Single-environment PPO overfit from the canonical OX2R starting molecule."""
import asyncio
from collections import Counter, deque
import fcntl
import gzip
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
from statistics import mean
import sys
import time

import tinker

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parent
OUT = ROOT / "results"
PARENT = WORK / "rl_cross_target_budgets_20261211"
sys.path.insert(0, str(PARENT))
import train10 as parent
import provider

read, save, digest = parent.read, parent.save, parent.digest
BASE_MODEL = parent.FREE_MODEL
UPDATES = 100
MAX_GROUPS = 175
EVAL_AT = (50, 100)
EVAL_SEEDS = list(range(847781000, 847781016))
TRAIN_SEED = 847782000
CAP = 16384
SAVE_EVERY = 5
PIPELINE_DEPTH = 4
OBSERVATION = provider.observation


def observe_with_cap(episode, feedback, contract):
    observation = OBSERVATION(episode, feedback, contract)
    observation["response_token_limit"] = CAP
    return observation


def status(phase, **fields):
    record = dict(phase=phase, at=time.time(), **fields)
    save(OUT / "progress.json", record)
    print(json.dumps(record), flush=True)


def verify_route(row, graph, renderer, config):
    """Replay the union of legal shortest paths from the start to each elite."""
    ep = parent.Episode(row, graph)
    start = ep.measured[0]
    elites = parent.elite_nodes(ep)
    assert len(elites) == 3 and start not in elites
    predecessor = {start: None}
    queue = deque([start])
    while queue:
        current = queue.popleft()
        for node in sorted(ep.adj[current], key=ep.to_id.get):
            if node not in predecessor:
                predecessor[node] = current
                queue.append(node)
    needed = set()
    for elite in elites:
        node = elite
        while node != start:
            needed.add(node)
            node = predecessor[node]
    actions = [ep.to_id[node] for node in predecessor if node in needed]
    assert len(actions) <= row["additional_budget"]
    max_prompt_tokens = 0
    for index in range(row["additional_budget"]):
        observation = observe_with_cap(ep, (), config["contract"])
        assert observation["measurements_remaining"] == row["additional_budget"] - index
        assert observation["prior_decisions"] == [{"rationale": a["rationale"]} for a in ep.history]
        assert all(set(choice) == {"compound_id", "smiles"} for choice in observation["available_choices"])
        assert len(observation["available_choices"]) == len(ep.frontier())
        _, prompt, _ = parent.render(renderer, observation, config)
        max_prompt_tokens = max(max_prompt_tokens, prompt.length)
        try:
            ep.step(dict(action="assay", compound_id=ep.to_id[start], rationale="Repeat the supplied assay."))
        except parent.InvalidAction:
            pass
        else:
            raise RuntimeError("The runner accepted a duplicate measurement")
        compound_id = actions[index] if index < len(actions) else ep.to_id[ep.frontier()[0]]
        ep.step(dict(action="assay", compound_id=compound_id, rationale="Verify a legal assay transition."))
        if index + 1 == len(actions):
            assert ep.score()["elite_recovered"] == len(elites)
    assert ep.terminal == "budget_exhausted" and ep.score()["elite_recall_percent"] == 100
    return actions, max_prompt_tokens


def prepare():
    parent.engine.ROOT = ROOT
    parent.engine.OUT = OUT
    provider.observation = observe_with_cap
    sources = read(parent.REF / "frozen-hashes.json")
    for path, expected in sources.items():
        assert digest(parent.REF / path) == expected, path

    prior_plan_path = PARENT / "results/train10/plan.json"
    prior_plan = read(prior_plan_path)
    ox2r = prior_plan["cases"]["OX2R"]
    item = read(parent.CANONICAL / "manifest.private.json")["environments"][ox2r["environment_id"]]
    input_path, graph_path = [Path(item[key]) for key in ("input_path", "graph_path")]
    assert digest(input_path) == ox2r["input_sha256"] == item["input_sha256"]
    assert digest(graph_path) == ox2r["graph_sha256"] == item["graph_sha256"]
    raw = graph_path.read_bytes()
    graph = json.loads(gzip.decompress(raw) if raw.startswith(b"\x1f\x8b") else raw)
    row = dict(read(input_path), prefix_actions=[])
    assert row["environment_id"] == graph["environment_id"] == ox2r["environment_id"]
    assert len(graph["nodes"]) == 68 and row["budget_percent"] == 30
    assert row["total_budget"] == len(graph["nodes"]) * 30 // 100 == 20
    assert row["additional_budget"] == 19
    protein = row["public_context"]["assayed_protein"]
    hashes = sorted(hashlib.sha256(chain["amino_acid_sequence"].encode()).hexdigest() for chain in protein["chains"])
    assert hashes == ox2r["protein_sequence_sha256"]
    config = dict(prior_plan["config"], display_name="OX2R full-start 30% PPO, 100 updates",
                  target_updates=UPDATES, max_groups=MAX_GROUPS, new_assays=19,
                  eval_checkpoints=[0, *EVAL_AT], eval_seeds=EVAL_SEEDS, training_seed_base=TRAIN_SEED,
                  max_new_tokens=CAP)
    assert config["model"] == BASE_MODEL and config["auxiliary_progress_weight"] == 0
    backend = parent.Backend(config, parent.engine.Meter(config))
    ep = parent.Episode(row, graph)
    initial = observe_with_cap(ep, (), config["contract"])
    assert len(initial["assay_history"]) == 1 and not initial["prior_decisions"]
    assert not {"source", "background_activity", "context_limitation"} & initial["assay_context"].keys()
    messages, prompt, _ = parent.render(backend.renderer, initial, config)
    public_state = {key: value for key, value in initial.items() if key not in ("task", "assay_context")}
    assert json.loads(messages[1]["content"]) == public_state
    route, tested_max_prompt_tokens = verify_route(row, graph, backend.renderer, config)
    plan = dict(environment_id=row["environment_id"], target=row["target"], compounds=len(graph["nodes"]),
                start_compound=ep.to_id[row["start_id"]], start="canonical supplied measurement only",
                budget_percent=30, total_budget=20, new_assays=19, elites=3,
                protein_sequence_status=protein["sequence_status"], protein_hashes=hashes,
                input_sha256=digest(input_path), graph_sha256=digest(graph_path),
                prior_plan_sha256=digest(prior_plan_path), prior_runner_sha256=digest(parent.__file__),
                source_hashes=sources, runner_sha256=digest(__file__), pipeline_depth=PIPELINE_DEPTH,
                checkpoint_interval=SAVE_EVERY, config=config, initialization="fresh rank-8 LoRA and Adam",
                reward="newly measured elite count divided by 3, undiscounted reward-to-go, same-turn leave-one-out",
                runtime={name: version(name) for name in ("tinker", "tml-renderers", "torch", "numpy")},
                all_elites_reachable_in=len(route), tested_max_prompt_tokens=tested_max_prompt_tokens)
    plan_path = OUT / "plan.json"
    if plan_path.exists():
        assert read(plan_path) == plan
    else:
        save(plan_path, plan)
        save(OUT / "initial-prompt.json", dict(messages=messages, token_ids=prompt.to_ints()))
        save(OUT / "private-reachability.json", dict(witness_assays=route))
    return backend, row, graph


async def evaluate(backend, sampler, policy, row, graph, label):
    folder = OUT / "evaluation" / label
    path = folder / "summary.json"
    if path.exists():
        summary = read(path)
        assert summary["policy"] == policy and [r["seed"] for r in summary["episodes"]] == EVAL_SEEDS
        return summary
    episodes = []
    for offset in range(0, len(EVAL_SEEDS), 8):
        seeds = EVAL_SEEDS[offset:offset + 8]
        status("evaluating", stage=label, complete=len(episodes), total=len(EVAL_SEEDS))
        scores, _ = await backend.batch(sampler, folder / f"batch-{offset // 8}", seeds, policy, row, graph)
        episodes.extend(scores)
    summary = dict(policy=policy, episodes=episodes, mean_new_assays=mean(r["new_assays"] for r in episodes),
                   **parent.metrics(episodes))
    save(path, summary)
    status("evaluated", stage=label, **{key: val for key, val in summary.items() if key not in ("episodes", "policy")})
    return summary


def compare(before, after):
    assert [x["seed"] for x in before["episodes"]] == [x["seed"] for x in after["episodes"]]
    changes = [b["new_elites"] - a["new_elites"] for a, b in zip(before["episodes"], after["episodes"], strict=True)]
    counts = Counter({0: 1})
    for difference in changes:
        equiv = Counter()
        for total, ways in counts.items():
            equiv[total + difference] += ways
            equiv[total - difference] += ways
        counts = equiv
    p = sum(n for difference, n in counts.items() if abs(difference) >= abs(sum(changes))) / 2**len(changes)
    return dict(paired_mean_recall_change_pp=100 * mean(changes) / 3, paired_sign_flip_p=p,
                improved=sum(d > 0 for d in changes), regressed=sum(d < 0 for d in changes))


async def experiment():
    backend, row, graph = prepare()
    config = backend.config
    state_path = OUT / "resume.json"
    state = read(state_path) if state_path.exists() else dict(checkpoint=None, updates=0, groups=0, milestones={})
    if not (OUT / "evaluation/base/summary.json").exists():
        service = tinker.ServiceClient(display_name=config["display_name"] + " baseline")
        succeeded = False
        try:
            sampler = await backend.meter.wait(service.create_sampling_client(base_model=BASE_MODEL))
            await evaluate(backend, backend.limit(sampler), BASE_MODEL, row, graph, "base")
            succeeded = True
        finally:
            await asyncio.wait_for(service.close("success" if succeeded else "errored"), timeout=30)
    baseline = read(OUT / "evaluation/base/summary.json")

    succeeded = False
    try:
        status("opening_trainer", updates=state["updates"])
        save(OUT / "provider-info.json", await backend.connect(state["checkpoint"]))
        if state["checkpoint"] is None:
            state["checkpoint"] = await backend.save_state("ox2r-start30-update-000")
            save(state_path, state)
        await backend.prune({state["checkpoint"], *state["milestones"].values()}, final=True)

        async def snapshot():
            return backend.limit(await backend.meter.wait(backend.training.save_weights_and_get_sampling_client()))

        async def discard(_):
            await backend.close(False)
            backend.service = None

        sampler = await snapshot()
        updates = state["updates"]
        session = OUT / "sessions" / backend.training.model_id.replace(":", "-")
        for group in range(state["groups"], MAX_GROUPS):
            if updates in EVAL_AT:
                await evaluate(backend, sampler, state["checkpoint"], row, graph, f"update-{updates}")
            if updates >= UPDATES:
                break
            behavior = f"{backend.training.model_id}/update-{updates}"
            folder = session / f"group-{group + 1:03d}"
            seeds = list(range(TRAIN_SEED + group * config["group_size"],
                               TRAIN_SEED + (group + 1) * config["group_size"]))
            status("sampling_training", updates=updates, saved_updates=state["updates"], group=group + 1)
            started = time.monotonic()
            scores, traces = await backend.batch(sampler, folder, seeds, behavior, row, graph)
            sampling_time = time.monotonic() - started
            advantages, credit = parent.turn_advantages(scores, traces, assignment="reward_to_go")
            save(folder / "credit.json", credit)
            signal = any(a != 0 for lane in advantages for a in lane)
            metrics = parent.metrics(scores)
            train_time = None
            if signal:
                chunks = parent.split_records(traces, advantages, config["backward_token_budget"], config["backward_max_records"])
                status("updating", updates=updates, saved_updates=state["updates"], group=group + 1,
                       chunks=len(chunks), mean_recall_percent=metrics["mean_recall_percent"])
                started = time.monotonic()
                diagnostics, optim = await parent.guarded_update(
                    backend.training, chunks, config, behavior, discard,
                    pipeline_depth=PIPELINE_DEPTH, await_call=backend.meter.wait)
                train_time = time.monotonic() - started
                updates += 1
                save(folder / "native-ppo.json", diagnostics)
                save(folder / "optimizer.json", optim.model_dump(mode="json"))
                metrics.update(loss=diagnostics["loss_sum"], gradient_norm=optim.metrics["unclipped_grad_l2:mean"])
            metrics.update(group=group + 1, updates=updates, signal=signal, sampling_seconds=sampling_time,
                           updating_seconds=train_time, mean_new_assays=mean(r["new_assays"] for r in scores),
                           elite_counts=[r["new_elites"] for r in scores])
            save(folder / "metrics.json", metrics)
            if (signal and updates % SAVE_EVERY == 0) or group + 1 == MAX_GROUPS:
                if state["updates"] != updates:
                    state["checkpoint"] = await backend.save_state(f"ox2r-start30-update-{updates:03d}")
                state.update(updates=updates, groups=group + 1)
                if updates in EVAL_AT:
                    state["milestones"][str(updates)] = state["checkpoint"]
                save(state_path, state)
                await backend.prune({state["checkpoint"], *state["milestones"].values()}, final=True)
            status("trained_group", saved_updates=state["updates"], **metrics)
            if signal:
                sampler = await snapshot()

        assert state["updates"] == updates
        final = await evaluate(backend, sampler, state["checkpoint"], row, graph, f"update-{updates}")
        summary = {"base": baseline, f"update-{updates}": final}
        midway = OUT / "evaluation/update-50/summary.json"
        if midway.exists():
            summary["update-50"] = read(midway)
        outcome = "complete" if updates == UPDATES else "group_cap"
        save(OUT / "report.json", dict(status=outcome, updates=updates, groups=state["groups"],
             checkpoint=state["checkpoint"], new_assays=row["additional_budget"], total_budget=row["total_budget"],
             evaluations=summary, paired_vs_base={key: compare(baseline, val) for key, val in summary.items() if key != "base"},
             scope="In-environment overfit from the canonical initial state. Same evaluation seeds across policies."))
        status(outcome, updates=updates, groups=state["groups"])
        succeeded = True
    finally:
        await backend.close(succeeded)


async def run():
    for attempt in range(3):
        try:
            await experiment()
            return
        except (parent.LikelihoodMismatch, TimeoutError, tinker.APIConnectionError,
                tinker.RateLimitError, tinker.InternalServerError) as error:
            save(OUT / f"interruption-{time.time_ns()}.json", dict(attempt=attempt, error=str(error)))
            if attempt == 2:
                raise
            status("recovering", error=type(error).__name__, next_attempt=attempt + 2)
            await asyncio.sleep(15)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with (OUT / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if "--preflight" in sys.argv:
            prepare()
        elif not (OUT / "report.json").exists():
            try:
                asyncio.run(run())
            except BaseException as error:
                status("interrupted", error=type(error).__name__, reason=str(error))
                raise
