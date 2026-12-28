"""Continue the canonical OX2R overfit from PPO update 250 through update 400."""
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
PREVIOUS_RUN = WORK / "rl_ox2r142_start20_ppo250_20261216"
PREVIOUS = PREVIOUS_RUN / "results"
START_UPDATE = 250
sys.path.insert(0, str(PARENT))
import train10 as parent
import provider

read, save, digest = parent.read, parent.save, parent.digest
BASE_MODEL = parent.FREE_MODEL
ENVIRONMENT_ID = "bindingdb_patents_0b85b4e506735299__8087f04324ee"
ASSAY_PERCENT = 20
POOL_SIZE = 142
TOTAL_BUDGET = 28
NEW_ASSAYS = TOTAL_BUDGET - 1
ELITES = 7
UPDATES = 400
MAX_GROUPS = 550
EVAL_AT = (300, 350, 400)
RETRIES_PER_CHECKPOINT = 4
EVAL_SEEDS = list(range(847791000, 847791016))
TRAIN_SEED = 847792000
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
    assert len(elites) == ELITES and start not in elites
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

    previous_plan = read(PREVIOUS / "plan.json")
    previous_resume = read(PREVIOUS / "resume.json")
    previous_report = read(PREVIOUS / "report.json")
    assert digest(PREVIOUS_RUN / "train.py") == previous_plan["runner_sha256"]
    assert digest(parent.__file__) == previous_plan["prior_runner_sha256"]
    assert previous_plan["source_hashes"] == sources
    runtime = {name: version(name) for name in previous_plan["runtime"]}
    assert runtime == previous_plan["runtime"]
    assert runtime["tinker"] == "0.43.0"
    assert previous_report["status"] == "complete"
    assert previous_report["updates"] == previous_resume["updates"] == START_UPDATE
    assert previous_report["groups"] == previous_resume["groups"] < MAX_GROUPS
    assert previous_report["checkpoint"] == previous_resume["checkpoint"]
    assert previous_resume["milestones"][str(START_UPDATE)] == previous_resume["checkpoint"]
    manifest_path = parent.CANONICAL / "manifest.private.json"
    item = read(manifest_path)["environments"][ENVIRONMENT_ID]
    assert ENVIRONMENT_ID in read(parent.CANONICAL / "plan.private.json")["inputs"]
    input_path, graph_path = [Path(item[key]) for key in ("input_path", "graph_path")]
    assert digest(input_path) == item["input_sha256"] == previous_plan["input_sha256"]
    assert digest(graph_path) == item["graph_sha256"] == previous_plan["graph_sha256"]
    raw = graph_path.read_bytes()
    graph = json.loads(gzip.decompress(raw) if raw.startswith(b"\x1f\x8b") else raw)
    row = dict(read(input_path), prefix_actions=[], budget_percent=ASSAY_PERCENT,
               total_budget=TOTAL_BUDGET, additional_budget=NEW_ASSAYS)
    assert row["environment_id"] == graph["environment_id"] == ENVIRONMENT_ID
    assert len(graph["nodes"]) == POOL_SIZE
    assert len(graph["nodes"]) * ASSAY_PERCENT // 100 == TOTAL_BUDGET
    assert row["target"] == "Orexin receptor type 2"
    assert "Ki for Orexin receptor type 2" in row["public_context"]["assay_description"]
    protein = row["public_context"]["assayed_protein"]
    hashes = sorted(hashlib.sha256(chain["amino_acid_sequence"].encode()).hexdigest() for chain in protein["chains"])
    assert hashes == ["e6a80905b838e43a89b0ad4e131b00b60220ad862701cd82a95e3ce4070fa1db"]
    prior_config = previous_plan["config"]
    assert prior_config["training_seed_base"] == TRAIN_SEED and prior_config["eval_seeds"] == EVAL_SEEDS
    assert prior_config["model"] == BASE_MODEL and prior_config["auxiliary_progress_weight"] == 0
    assert prior_config["new_assays"] == NEW_ASSAYS and prior_config["max_new_tokens"] == CAP
    assert previous_plan["checkpoint_interval"] == SAVE_EVERY and previous_plan["pipeline_depth"] == PIPELINE_DEPTH
    config = dict(prior_config, display_name="OX2R 142-compound pool PPO continuation to update 400",
                  target_updates=UPDATES, max_groups=MAX_GROUPS,
                  eval_checkpoints=[*prior_config["eval_checkpoints"], *EVAL_AT])
    backend = parent.Backend(config, parent.engine.Meter(config))
    ep = parent.Episode(row, graph)
    initial = observe_with_cap(ep, (), config["contract"])
    assert len(initial["assay_history"]) == 1 and not initial["prior_decisions"]
    assert not {"source", "background_activity", "context_limitation"} & initial["assay_context"].keys()
    messages, prompt, _ = parent.render(backend.renderer, initial, config)
    public_state = {key: value for key, value in initial.items() if key not in ("task", "assay_context")}
    assert json.loads(messages[1]["content"]) == public_state
    route, tested_max_prompt_tokens = verify_route(row, graph, backend.renderer, config)
    initial_prompt = dict(messages=messages, token_ids=prompt.to_ints())
    assert initial_prompt == read(PREVIOUS / "initial-prompt.json")
    assert len(route) == previous_plan["all_elites_reachable_in"]
    assert tested_max_prompt_tokens == previous_plan["tested_max_prompt_tokens"]
    allowed_changes = {"display_name", "target_updates", "max_groups", "eval_checkpoints"}
    assert {key: value for key, value in config.items() if key not in allowed_changes} == {
        key: value for key, value in prior_config.items() if key not in allowed_changes
    }
    plan = dict(previous_plan, runner_sha256=digest(__file__), config=config, runtime=runtime,
                initialization="restore model and optimizer from update 250",
                recovery=dict(retries_per_checkpoint=RETRIES_PER_CHECKPOINT,
                              checkpoint_interval=SAVE_EVERY,
                              idle_sleep_prevention="caffeinate -i -s -w worker_pid"),
                starting_updates=previous_resume["updates"], starting_groups=previous_resume["groups"],
                starting_checkpoint=previous_resume["checkpoint"], previous_run=str(PREVIOUS_RUN),
                previous_plan_sha256=digest(PREVIOUS / "plan.json"),
                previous_report_sha256=digest(PREVIOUS / "report.json"),
                previous_resume_sha256=digest(PREVIOUS / "resume.json"))
    plan_path = OUT / "plan.json"
    if plan_path.exists():
        assert read(plan_path) == plan
    else:
        save(plan_path, plan)
        save(OUT / "initial-prompt.json", initial_prompt)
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
    return dict(paired_mean_recall_change_pp=100 * mean(changes) / ELITES, paired_sign_flip_p=p,
                improved=sum(d > 0 for d in changes), regressed=sum(d < 0 for d in changes))


async def experiment():
    backend, row, graph = prepare()
    config = backend.config
    state_path = OUT / "resume.json"
    state = read(state_path) if state_path.exists() else read(PREVIOUS / "resume.json")
    assert state["updates"] >= START_UPDATE and state["checkpoint"]
    prior_evaluations = read(PREVIOUS / "report.json")["evaluations"]
    baseline = prior_evaluations["base"]
    assert [r["seed"] for r in baseline["episodes"]] == EVAL_SEEDS

    succeeded = False
    try:
        status("opening_trainer", updates=state["updates"])
        save(OUT / "provider-info.json", await backend.connect(state["checkpoint"]))
        if not state_path.exists():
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
            if updates in EVAL_AT[:-1]:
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
                    state["checkpoint"] = await backend.save_state(f"ox2r142-start20-update-{updates:03d}")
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
        summary = dict(prior_evaluations)
        for milestone in EVAL_AT[:-1]:
            evaluation_path = OUT / f"evaluation/update-{milestone}/summary.json"
            if evaluation_path.exists():
                summary[f"update-{milestone}"] = read(evaluation_path)
        summary[f"update-{updates}"] = final
        outcome = "complete" if updates == UPDATES else "group_cap"
        save(OUT / "report.json", dict(status=outcome, updates=updates, groups=state["groups"],
             checkpoint=state["checkpoint"], new_assays=row["additional_budget"], total_budget=row["total_budget"],
             evaluations=summary, paired_vs_base={key: compare(baseline, val) for key, val in summary.items() if key != "base"},
             paired_vs_update_250={label: compare(prior_evaluations["update-250"], summary[label])
                                   for label in summary if label not in prior_evaluations},
             scope="Continuation of the in-environment overfit from update 250. Same evaluation seeds across policies."))
        status(outcome, updates=updates, groups=state["groups"])
        succeeded = True
    finally:
        await backend.close(succeeded)


async def run():
    retries_at_checkpoint = Counter()
    while True:
        try:
            await experiment()
            return
        except (parent.LikelihoodMismatch, TimeoutError, tinker.APIConnectionError,
                tinker.RateLimitError, tinker.InternalServerError, tinker.TinkerError) as error:
            # Expired sampling sessions have to be restored from the last saved optimizer state.
            transient = isinstance(error, (parent.LikelihoodMismatch, TimeoutError, tinker.APIConnectionError,
                                           tinker.RateLimitError, tinker.InternalServerError))
            sampling_session_expired = (
                "retrieve_futures polling failed for sampling session" in str(error)
                and "expired due to lack of heartbeat activity" in str(error)
            )
            if not (transient or sampling_session_expired):
                raise
            state_path = OUT / "resume.json"
            saved = read(state_path) if state_path.exists() else read(PREVIOUS / "resume.json")
            checkpoint = saved["checkpoint"]
            retries_at_checkpoint[checkpoint] += 1
            retry = retries_at_checkpoint[checkpoint]
            diagnostics = getattr(error, "audits", None)
            save(OUT / f"interruption-{time.time_ns()}.json",
                 dict(retry=retry, saved_updates=saved["updates"], checkpoint=checkpoint,
                      error=str(error), likelihood_audit=diagnostics))
            if retry > RETRIES_PER_CHECKPOINT:
                raise
            delay = min(60, 15 * retry)
            status("recovering", error=type(error).__name__, saved_updates=saved["updates"],
                   retry=retry, retry_after_seconds=delay)
            await asyncio.sleep(delay)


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
