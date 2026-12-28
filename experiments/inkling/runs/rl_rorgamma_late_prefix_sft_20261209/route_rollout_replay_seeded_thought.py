"""Repair sparse native demonstration coverage by seeding the training thought."""
import argparse
import asyncio
import fcntl

import route_rollout_replay_continue as continuation

prior, route, rl = continuation.prior, continuation.route, continuation.rl
tinker, audit, sequential = prior.tinker, prior.audit, prior.sequential
SOURCE = continuation.OUT
OUT = SOURCE / "seeded-thought"
SEED = 833600000
native_pair = prior.native_pair


def prepare():
    row, graph, plan, original, _, _ = prior.prepare()
    report = rl.read(SOURCE / "report.json")
    episode = rl.Episode(row, graph)
    source_runs = [*report["checks"], report["temperature_0_2"]]
    best = max(source_runs, key=lambda x: x["optimal_prefix"])
    if best["optimal_prefix"] > report["verified_prefix"]:
        history = []
        root = SOURCE / "from-start" / str(best["seed"])
        for i, expected in enumerate(best["records"][:best["optimal_prefix"]]):
            item = rl.read(root / f"assay-{i+1:02d}" / f"{best['seed']+i}.json")
            observation = route.observation(episode)
            choice = route.choice_for(observation, plan["elites"])
            assert item["input_ids"] == choice.ids and item["picked"] == expected["compound"]
            assert prior.valid_target(item, set(plan["actions"]))
            action = rl.parse(item["text"])
            history.append(dict(action=action, observation=observation,
                                example=route.training_example(choice, item, choice)))
            episode.step(action)
        source_kind = "free-rollout"
    else:
        history = rl.read(SOURCE / "history.json")["steps"]
        assert len(history) == report["verified_prefix"]
        for item in history:
            assert route.observation(episode) == item["observation"]
            episode.step(item["action"])
        source_kind = "staged-probes"
    actions = [item["action"]["compound_id"] for item in history]
    assert len(actions) == len(set(actions)) and set(actions).issubset(plan["actions"])
    receipt = dict(checkpoint=report["checkpoint"], accepted_prefix=actions, prefix_source=source_kind,
                   source_updates=report["updates"], code_sha256=rl.digest(__file__))
    return row, graph, plan, original, episode, history, receipt


async def seeded_pair(sampler, version, plain, target, obs, plan, folder, seed):
    examples = await native_pair(sampler, version, plain, target, obs, plan, folder, seed)
    if len(examples) >= 2:
        return examples
    choice = route.choice_for(obs, plan["elites"])
    assert choice.ids == plain.ids and not plain.prefill
    cue = f"I will assay compound {target}. "
    prefix = [audit.MODEL, audit.THINK] + choice.renderer.tokenizer.encode_ordinary(cue)
    sequential.add_prefill(choice, prefix)
    drawn = await rl.collect(sampler, choice, list(range(seed+10, seed+16)), version, folder / "seeded-thinking")
    deduplicated = {tuple(e["completion"]): e for e in examples}
    for sample in drawn:
        ids = tuple(prefix + sample["output_ids"])
        if (sample["picked"] == target and audit.thinking_tokens(ids) >= route.THINK_MIN
                and route.qualifies(dict(sample, output_ids=list(ids)), target)):
            demonstration = route.training_example(plain, sample, choice)
            deduplicated.setdefault(ids, dict(demonstration, training_thought_cue=cue))
    rl.save(folder / "seeded-thinking" / "selection.json",
            dict(cue=cue, accepted=[e["source_seed"] for e in deduplicated.values()],
                 initially_native=[e["source_seed"] for e in examples]))
    return list(deduplicated.values())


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
        continuation.OUT = route.OUT = OUT
        continuation.SEED = SEED
        continuation.NAME = "ror-gamma-seeded-thought-training"
        prior.native_pair = seeded_pair
        try:
            asyncio.run(continuation.run(*inputs))
        except Exception as exc:
            route.status("interrupted", error_type=type(exc).__name__, reason=str(exc))
            raise


if __name__ == "__main__":
    main()
