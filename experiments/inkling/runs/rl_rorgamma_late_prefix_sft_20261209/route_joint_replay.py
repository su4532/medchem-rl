"""Rehearse all verified RORγ decisions together and evaluate fresh rollouts."""
import argparse
import asyncio
import fcntl
import time

import train_route_action_then_thinking as sequential

route, rl, tinker, audit = sequential.route, sequential.rl, sequential.tinker, sequential.audit
SOURCE = sequential.OUT
OUT = SOURCE / "joint-replay"
SEED = 831100000


def prepare():
    row, graph, plan = sequential.setup()
    state = rl.read(SOURCE / "manifest.json")
    plan["actions"] = [item["action"]["compound_id"] for item in state["passed"]]
    assert len(plan["actions"]) == 22 and len(set(plan["actions"])) == 22
    route.OUT = OUT
    examples = []
    episode = rl.Episode(row, graph)
    for item, target in zip(state["passed"], plan["actions"]):
        observation = route.observation(episode)
        assert observation == item["observation"]
        choice = route.choice_for(observation, plan["elites"])
        assert item["example"]["input_ids"] == choice.ids and not choice.prefill
        example = sequential.weighted_native(item["example"], choice, target, plan)
        output = dict(tokens=example["completion"], stop_reason="stop")
        assert choice.score(output)["picked"] == target
        assert audit.thinking_tokens(example["completion"]) >= route.THINK_MIN
        assert len(example["weights"]) == len(choice.ids) + len(example["completion"]) - 1
        assert not any(example["weights"][:len(choice.ids)-1])
        examples.append(example)
        episode.step(item["action"])
    assert episode.score()["elite_recovered"] == 16
    batches = [examples[index::4] for index in range(4)]
    for batch in batches:
        assert sum(len(e["input_ids"])+len(e["completion"]) for e in batch) < 88_000
    receipt = dict(source=state["checkpoint"], source_updates=state["updates"], route=plan["actions"],
                   demonstration_seeds=[[e["source_seed"] for e in batch] for batch in batches],
                   learning_rate=sequential.LR, batch_count=len(batches), passes=2,
                   optimizer="fresh Adam", effort=route.EFFORT, cap=route.CAP,
                   code_sha256=rl.digest(__file__))
    return row, graph, plan, state, batches, receipt


async def evaluate(sampler, version, row, graph, plan, name, seeds):
    return await route.rollout(sampler, version, row, graph, seeds, name, plan)


def completed(rollout):
    decisions = rollout["decisions"][:22]
    return (rollout["route_prefix"] == 22
            and all(d["reasoning_tokens"] >= route.THINK_MIN for d in decisions))


async def run(row, graph, plan, state, batches):
    start = time.monotonic()
    route.status("checking-checkpoint-capacity", verified=22)
    capacity = await rl.requirement_checks(1, check_training=True)
    rl.save(OUT / "capacity.json", capacity)
    service = tinker.ServiceClient(display_name="RORgamma full verified route rehearsal")
    success = False
    try:
        route.status("restoring-checkpoint", verified=22)
        trainer = await rl.wait(service.create_training_client_from_state(state["checkpoint"]))
        model = trainer.get_info().model_dump(mode="json")
        assert model["model_data"]["model_name"] == rl.FREE_MODEL and model["lora_rank"] == sequential.sft.RANK
        rl.save(OUT / "provider.json", model)
        evaluations = []
        checkpoint = None
        updates = 0
        for dose in (1, 2):
            for batch in batches:
                if (OUT / "STOP").exists():
                    raise RuntimeError("Paused by request")
                route.status("balanced-replay", verified=22, updates=updates, pass_number=dose)
                await route.optimize(trainer, batch, OUT / f"update-{updates+1:02d}", sequential.LR)
                updates += 1
            sampler, version = await sequential.publish(trainer, 22, updates)
            route.status("checking-assay-2", verified=22, updates=updates, pass_number=dose)
            choice = route.choice_for(state["passed"][1]["observation"], plan["elites"])
            seed = SEED + dose*10000
            samples = await rl.collect(sampler, choice, list(range(seed, seed+3)), version,
                                       OUT / f"pass-{dose}" / "assay-02")
            gate = dict(hits=sum(route.qualifies(r, plan["actions"][1]) for r in samples),
                        choices=[r["picked"] for r in samples], trials=len(samples))
            rl.save(OUT / f"pass-{dose}" / "gate.json", gate)
            if gate["hits"] < 2 and dose == 1:
                evaluations.append(dict(updates=updates, assay_2=gate))
                continue
            route.status("evaluating-free-rollouts", verified=22, updates=updates, pass_number=dose)
            rollouts = await evaluate(sampler, version, row, graph, plan, f"pass-{dose}/free",
                                      [seed+100, seed+200])
            # A cooler policy can preserve native reasoning while reducing decision variance.
            previous = rl.C["temperature"]
            try:
                rl.C["temperature"] = 0.2
                cooler = await evaluate(sampler, version, row, graph, plan, f"pass-{dose}/free-0.2", [seed+300])
            finally:
                rl.C["temperature"] = previous
            result = dict(updates=updates, assay_2=gate, free_rollouts=rollouts, temperature_0_2=cooler)
            evaluations.append(result)
            if any(completed(r) for r in [*rollouts, *cooler]) or dose == 2:
                candidate = await rl.wait(trainer.save_state("ror-gamma-joint-route", ttl_seconds=rl.TTL))
                checkpoint = candidate.path
                break
        rl.save(OUT / "report.json", dict(source=state["checkpoint"], checkpoint=checkpoint,
                evaluations=evaluations, seconds=time.monotonic()-start))
        route.status("complete", verified=22, updates=updates)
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
        row, graph, plan, state, batches, receipt = prepare()
        preflight = OUT / "preflight.json"
        if not args.run:
            rl.save(preflight, receipt)
            return
        if rl.read(preflight) != receipt:
            raise RuntimeError("Offline preflight no longer matches")
        try:
            asyncio.run(run(row, graph, plan, state, batches))
        except Exception as error:
            route.status("interrupted", error_type=type(error).__name__, reason=str(error))
            raise


if __name__ == "__main__":
    main()
