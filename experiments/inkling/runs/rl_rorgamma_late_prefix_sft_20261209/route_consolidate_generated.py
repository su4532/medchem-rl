"""Train jointly on an optimal route made from generated histories."""
import argparse
import asyncio
import fcntl
import time

import route_rollout_replay_seeded_thought as guided

prior, route, rl, tinker = guided.prior, guided.route, guided.rl, guided.tinker
sequential, audit = guided.sequential, guided.audit
OUT = guided.SOURCE / "consolidated-route"
SEED = 834600000


def prepare():
    row, graph, plan, original, episode, history, source = guided.prepare()
    best = rl.read(prior.OUT / "report.json")
    assert max(r["optimal_prefix"] for r in best["checks"]) == 13
    assert len(history) == 16
    record = dict(checkpoint=best["checkpoint"], demonstrated_prefix=source["accepted_prefix"],
                  prefix_source=source["checkpoint"], optimal_set=plan["actions"], effort=route.EFFORT,
                  cap=route.CAP, code_sha256=rl.digest(__file__))
    return row, graph, plan, original, episode, history, record


async def collect_suffix(trainer, sampler, version, episode, history, plan, original):
    provisional_updates = 0
    while len(history) < len(plan["actions"]):
        if (OUT / "STOP").exists():
            raise RuntimeError("Paused by request")
        index = len(history)+1
        obs = route.observation(episode)
        plain = route.choice_for(obs, plan["elites"])
        available = [i for i in plan["actions"] if i in plain.legal]
        assert available and not plain.prefill
        folder = OUT / f"demonstration-{index:02d}"
        seed = SEED + 1000*index
        route.status("collecting-targets", prefix=len(history), assay=index, provisional_updates=provisional_updates)
        sampled = await rl.collect(sampler, plain, list(range(seed, seed+3)), version, folder / "unprefilled")
        good = [x for x in sampled if prior.valid_target(x, available)]
        target = good[0]["picked"] if good else available[0]
        examples = [route.training_example(plain, x, plain) for x in good if x["picked"] == target]
        if not examples:
            written = await sequential.write_answers(sampler, version, obs, target, plan, folder / "answer-writer", seed+30)
            effort_zero = sequential.for_effort(obs, plan["elites"], 0., False)
            answers = [sequential.answer_example(effort_zero, item, emphasis=12.) for item in written]
            rehearsal = prior.rehearsal(history, original["passed"], index, plan)
            await prior.fit(trainer, answers, rehearsal, folder / "answer-sft", 1e-4)
            provisional_updates += 1
            sampler, version = await sequential.publish(trainer, index, provisional_updates)
        if len({tuple(x["completion"]) for x in examples}) < 2:
            examples.extend(await guided.seeded_pair(sampler, version, plain, target, obs, plan, folder, seed+100))
        unique = {tuple(x["completion"]): x for x in examples}
        if not unique:
            raise RuntimeError(f"No valid thinking demonstration for assay {index}")
        chosen = list(unique.values())[:2]
        parsed = plain.score(dict(tokens=chosen[0]["completion"], stop_reason="stop"))
        action = rl.parse(parsed["text"])
        assert action["compound_id"] == target and audit.thinking_tokens(chosen[0]["completion"]) >= route.THINK_MIN
        episode.step(action)
        history.append(dict(action=action, observation=obs, example=chosen[0], alternates=chosen[1:]))
        rl.save(OUT / "history.json", dict(history=history, provisional_updates=provisional_updates, score=episode.score()))
    return provisional_updates


def batches_for(history, plan):
    schedule = [[] for _ in range(4)]
    focus = dict(plan, final_compound_id_weight=96., stated_thinking_choice_weight=32.)
    for index, entry in enumerate(history):
        choice = route.choice_for(entry["observation"], plan["elites"])
        step_examples = [entry["example"], *entry.get("alternates", [])]
        for offset, example in enumerate(step_examples):
            assert example["input_ids"] == choice.ids
            target = entry["action"]["compound_id"]
            assert choice.score(dict(tokens=example["completion"], stop_reason="stop"))["picked"] == target
            weighted = sequential.weighted_native(example, choice, target, focus)
            schedule[(index+offset) % len(schedule)].append(weighted)
    # Early route choices get rehearsal throughout the update sequence.
    for index, batch in enumerate(schedule):
        anchor = schedule[index % 2][0]
        if anchor not in batch:
            batch.append(anchor)
    token_limit = 88_000
    batches = []
    for group in schedule:
        current = []
        for example in group:
            if current and sum(map(prior.token_count, current)) + prior.token_count(example) >= token_limit:
                batches.append(current)
                current = []
            current.append(example)
        if current:
            batches.append(current)
    return batches


async def forced_history_checks(sampler, version, history, plan):
    limit = asyncio.Semaphore(6)

    async def two(index, entry):
        async with limit:
            obs = entry["observation"]
            choice = route.choice_for(obs, plan["elites"])
            assert not choice.prefill
            target = entry["action"]["compound_id"]
            seed = SEED + 500000 + 10*index
            rows = await rl.collect(sampler, choice, [seed, seed+1], version, OUT / "retention" / f"assay-{index+1:02d}")
            return dict(assay=index+1, target=target, choices=[r["picked"] for r in rows],
                        target_with_thinking=sum(route.qualifies(r, target) for r in rows))

    return await asyncio.gather(*(two(index, entry) for index, entry in enumerate(history)))


async def run(row, graph, plan, original, episode, history, record):
    started = time.monotonic()
    prior.OUT = route.OUT = OUT
    await rl.requirement_checks(1, check_training=True)
    service = tinker.ServiceClient(display_name="RORgamma consolidating complete generated route")
    success = False
    try:
        route.status("restoring-best-from-start", prefix=len(history))
        trainer = await rl.wait(service.create_training_client_from_state(record["checkpoint"]))
        assert trainer.get_info().model_data.model_name == rl.FREE_MODEL
        sampler, version = await sequential.publish(trainer, len(history), 0)
        initial = await collect_suffix(trainer, sampler, version, episode, history, plan, original)
        assert len(history) == 22 and episode.score()["elite_recovered"] == 16
        batches = batches_for(history, plan)
        updates = initial
        for dose in range(2):
            for batch in batches:
                if (OUT / "STOP").exists():
                    raise RuntimeError("Paused by request")
                route.status("consolidating-full-route", prefix=22, updates=updates, pass_number=dose+1)
                await route.optimize(trainer, batch, OUT / f"joint-update-{updates+1:02d}", sequential.LR)
                updates += 1
        sampler, version = await sequential.publish(trainer, 22, updates)
        saved = await rl.wait(trainer.save_state("ror-gamma-consolidated-generated-route", ttl_seconds=rl.TTL))
        route.status("checking-full-route", updates=updates)
        checks, forced = await asyncio.gather(
            asyncio.gather(*(prior.free_check(sampler, version, row, graph, plan, SEED+offset)
                             for offset in (901000, 902000))),
            forced_history_checks(sampler, version, history, plan))
        rl.save(OUT / "history-checks.json", forced)
        previous = rl.C["temperature"]
        try:
            rl.C["temperature"] = 0.2
            route.status("checking-full-route-cooler", updates=updates)
            cooler = await prior.free_check(sampler, version, row, graph, plan, SEED+903000)
        finally:
            rl.C["temperature"] = previous
        rl.save(OUT / "report.json", dict(checkpoint=saved.path, route=[h["action"]["compound_id"] for h in history],
                routed_score=episode.score(), checks=checks, temperature_0_2=cooler, history_checks=forced,
                requested_checkpoint=record["checkpoint"], updates=updates, seconds=time.monotonic()-started))
        route.status("complete", updates=updates)
        success = True
    finally:
        await asyncio.wait_for(service.close("success" if success else "errored"), 30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    with (OUT / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (OUT / "report.json").exists():
            return
        inputs = prepare()
        preflight = OUT / "preflight.json"
        if not args.run:
            rl.save(preflight, inputs[-1])
            return
        if rl.read(preflight) != inputs[-1]:
            raise RuntimeError("Offline preflight no longer matches")
        route.OUT = OUT
        try:
            asyncio.run(run(*inputs))
        except Exception as error:
            route.status("interrupted", error_type=type(error).__name__, reason=str(error))
            raise


if __name__ == "__main__":
    main()
