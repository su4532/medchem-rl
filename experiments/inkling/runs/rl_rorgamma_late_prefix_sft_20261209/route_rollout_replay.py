"""Teach the missing suffix from Inkling's best on-route rollout history."""
import argparse
import asyncio
from collections import Counter
import fcntl
import time

import route_joint_replay as joint

sequential, route, rl, tinker, audit = joint.sequential, joint.route, joint.rl, joint.tinker, joint.audit
SOURCE = joint.SOURCE / "assay2-rehearsal"
OUT = joint.SOURCE / "rollout-history"
SEED = 831500000
PASSED = 2
PROBES = 3
CHECKPOINT = "ror-gamma-rollout-history"


def prepare():
    row, graph, plan, state, _, _ = joint.prepare()
    route.OUT = OUT
    checkpoint = rl.read(SOURCE / "report.json")["checkpoint"]
    episode = rl.Episode(row, graph)
    options = set(plan["actions"])
    source = SOURCE / "free" / "seed-831300100"
    traces = []
    for path in sorted(source.glob("step-*/*[0-9].json")):
        sample = rl.read(path)
        if sample["picked"] not in options:
            break
        observation = route.observation(episode)
        plain = route.choice_for(observation, plan["elites"])
        assert sample["input_ids"] == plain.ids and not plain.prefill
        assert route.qualifies(sample, sample["picked"])
        action = rl.parse(sample["text"])
        example = route.training_example(plain, sample, plain)
        traces.append(dict(action=action, example=example, observation=observation))
        episode.step(action)
        options.remove(sample["picked"])
    assert len(traces) == 9 and episode.score()["elite_recovered"] == 6
    # Prove the chosen prefix can still visit the exact verified 22 compounds.
    for target in plan["actions"]:
        if target in options:
            episode.step(dict(action="assay", compound_id=target, rationale="Assay this available candidate."))
    assert episode.score()["elite_recovered"] == 16
    preflight = dict(checkpoint=checkpoint, source_rollout=str(source),
                     prefix=[x["action"]["compound_id"] for x in traces], expected_set=plan["actions"],
                     prefix_trace_seeds=[x["example"]["source_seed"] for x in traces],
                     source_code_sha256=rl.digest(__file__), fresh_probes=PROBES, minimum_passes=PASSED)
    return row, graph, plan, state, traces, preflight


def valid_target(sample, allowed):
    return sample["picked"] in allowed and route.qualifies(sample, sample["picked"])


def token_count(example):
    return len(example["input_ids"]) + len(example["completion"])


def rehearsal(history, original, step, plan):
    # Protect the first two decisions while cycling through the later states.
    later = history[2:]
    selected = [history[0], history[1], later[(step-10) % len(later)], history[-1],
                original[2 + (step-10) % (len(original)-2)]]
    seen = set()
    replay = []
    for item in selected:
        example = item["example"]
        identity = example["source_seed"]
        if identity in seen:
            continue
        seen.add(identity)
        choice = route.choice_for(item["observation"], plan["elites"])
        replay.append(sequential.weighted_native(example, choice, item["action"]["compound_id"], plan))
    return replay


async def fit(trainer, demonstrations, replay, output, lr):
    examples = list(demonstrations)
    for example in replay:
        if sum(map(token_count, examples)) + token_count(example) < 88_000:
            examples.append(example)
    await route.optimize(trainer, examples, output, lr)


async def native_pair(sampler, version, plain, target, obs, plan, folder, seed):
    prefixed = sequential.add_prefill(route.choice_for(obs, plan["elites"]), [audit.MODEL, audit.THINK])
    rows = await rl.collect(sampler, prefixed, list(range(seed, seed+6)), version, folder / "prefilled-thinking")
    examples = {}
    for sample in rows:
        tokens = tuple(prefixed.prefill + sample["output_ids"])
        if sample["picked"] == target and audit.thinking_tokens(tokens) >= route.THINK_MIN:
            examples.setdefault(tokens, route.training_example(plain, sample, prefixed))
    return list(examples.values())


async def next_move(trainer, sampler, version, ep, original, history, plan, updates):
    step = len(history)+1
    folder = OUT / f"assay-{step:02d}"
    seed = SEED + 10000*step
    obs = route.observation(ep)
    plain = route.choice_for(obs, plan["elites"])
    assert not plain.prefill
    targets = [target for target in plan["actions"] if target in plain.legal]
    assert targets
    replay = rehearsal(history, original, step, plan)
    focus = dict(plan, final_compound_id_weight=128., stated_thinking_choice_weight=64.)
    target = None
    for attempt in range(4):
        route.status("checking-rollout-history", prefix=len(history), assay=step, updates=updates,
                     attempt=attempt, legal_optimal_compounds=targets)
        block = folder / f"attempt-{attempt}"
        trial_seed = seed + 100*attempt
        rows = await rl.collect(sampler, plain, list(range(trial_seed, trial_seed+PROBES)), version, block / "gate")
        qualified = [r for r in rows if valid_target(r, targets)]
        rl.save(block / "gate.json", dict(optimal_choices=targets, observations=[r["picked"] for r in rows],
                                          qualified=[r["picked"] for r in qualified]))
        if len(qualified) >= PASSED:
            most_common = Counter(r["picked"] for r in qualified).most_common(1)[0][0]
            chosen = next(r for r in qualified if r["picked"] == most_common)
            action = rl.parse(chosen["text"])
            example = route.training_example(plain, chosen, plain)
            result = dict(action=action, observation=obs, example=example, gate=block.name)
            rl.save(folder / "accepted.json", result)
            return result, sampler, version, updates
        if attempt == 3:
            break
        target = qualified[0]["picked"] if qualified else (target or targets[0])
        if qualified:
            demos = [route.training_example(plain, r, plain) for r in qualified if r["picked"] == target]
        else:
            # First teach a prospective rationale and action at effort zero.
            route.status("teaching-action-and-rationale", assay=step, prefix=len(history), target=target, updates=updates)
            writers = await sequential.write_answers(sampler, version, obs, target, plan, block / "rationales", trial_seed+10)
            answer = sequential.for_effort(obs, plan["elites"], 0., False)
            teaching = [sequential.answer_example(answer, r, emphasis=12.) for r in writers]
            await fit(trainer, teaching, replay, block / "action-update", 2e-4)
            updates += 1
            sampler, version = await sequential.publish(trainer, step, updates)
            route.status("sampling-native-thinking", assay=step, prefix=len(history), target=target, updates=updates)
            demos = await native_pair(sampler, version, plain, target, obs, plan, block, trial_seed+60)
        if not demos:
            continue
        # Apply separate updates for two distinct native thinking traces when available.
        for index, example in enumerate(demos[:2], 1):
            trace = sequential.weighted_native(example, plain, target, focus)
            await fit(trainer, [trace], replay, block / f"thinking-update-{index}", 2e-4)
            updates += 1
        sampler, version = await sequential.publish(trainer, step, updates)
    return None, sampler, version, updates


async def free_check(sampler, version, row, graph, plan, seed):
    episode = rl.Episode(row, graph)
    allowed = set(plan["actions"])
    records = []
    folder = OUT / "from-start" / str(seed)
    for index in range(len(allowed)):
        plain = route.choice_for(route.observation(episode), plan["elites"])
        sampled, = await rl.collect(sampler, plain, [seed+index], version, folder / f"assay-{index+1:02d}")
        good = valid_target(sampled, allowed)
        records.append(dict(compound=sampled["picked"], qualified=good,
                            thinking_tokens=audit.thinking_tokens(sampled["output_ids"]), failure=sampled["failure"]))
        if not good:
            break
        episode.step(rl.parse(sampled["text"]))
    result = dict(seed=seed, records=records, optimal_prefix=len(episode.measured)-1,
                  score=episode.score())
    rl.save(folder / "summary.json", result)
    return result


async def run(row, graph, plan, state, history, preflight):
    started = time.monotonic()
    checkpoint = preflight["checkpoint"]
    await rl.requirement_checks(1, check_training=True)
    service = tinker.ServiceClient(display_name="RORgamma replay on self-generated measurement histories")
    success = False
    destination = None
    try:
        route.status("restoring-checkpoint", prefix=len(history))
        trainer = await rl.wait(service.create_training_client_from_state_with_optimizer(checkpoint))
        assert trainer.get_info().model_data.model_name == rl.FREE_MODEL
        episode = rl.Episode(row, graph)
        for entry in history:
            episode.step(entry["action"])
        updates = 0
        sampler, version = await sequential.publish(trainer, len(history), updates)
        while len(history) < len(plan["actions"]):
            if (OUT / "STOP").exists():
                raise RuntimeError("Paused by request")
            result, sampler, version, updates = await next_move(
                trainer, sampler, version, episode, state["passed"], history, plan, updates)
            if result is None:
                break
            episode.step(result["action"])
            history.append(result)
            rl.save(OUT / "history.json", dict(steps=history, updates=updates, score=episode.score()))
            if updates and len(history) % 4 == 0:
                saved = await rl.wait(trainer.save_state(CHECKPOINT, overwrite=True, ttl_seconds=rl.TTL))
                destination = saved.path
                rl.save(OUT / "checkpoint.json", dict(checkpoint=destination, committed_steps=len(history), updates=updates))
        route.status("testing-from-start", prefix=len(history), updates=updates)
        checks = await asyncio.gather(
            *(free_check(sampler, version, row, graph, plan, SEED+offset) for offset in (901000, 902000, 903000)))
        if updates:
            saved = await rl.wait(trainer.save_state(CHECKPOINT, overwrite=True, ttl_seconds=rl.TTL))
            destination = saved.path
        rl.save(OUT / "report.json", dict(checkpoint=destination, source=checkpoint, verified_prefix=len(history),
                                       route=[x["action"]["compound_id"] for x in history],
                                       updates=updates, routed_score=episode.score(), checks=checks,
                                       seconds=time.monotonic()-started))
        route.status("complete", prefix=len(history), updates=updates)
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
        try:
            asyncio.run(run(*inputs))
        except Exception as error:
            route.status("interrupted", error_type=type(error).__name__, reason=str(error))
            raise


if __name__ == "__main__":
    main()
