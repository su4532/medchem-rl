"""Reinforce the earliest missed route decision using original native traces."""
import argparse
import asyncio
import fcntl
import time

import route_joint_replay as joint

route, rl, tinker = joint.route, joint.rl, joint.tinker
OUT = joint.SOURCE / "assay2-rehearsal"
SEED = 831300000


def prepare():
    row, graph, plan, state, batches, _ = joint.prepare()
    route.OUT = OUT
    checkpoint = rl.read(joint.OUT / "report.json")["checkpoint"]
    item = state["passed"][1]
    choice = route.choice_for(item["observation"], plan["elites"])
    target = plan["actions"][1]
    examples = {}
    for source in sorted(joint.SOURCE.glob("sessions/*/step-02/cycle-*/accepted-thinking-examples.json")):
        for example in rl.read(source):
            if example["input_ids"] != choice.ids:
                continue
            output = dict(tokens=example["completion"], stop_reason="stop")
            if (choice.score(output)["picked"] == target
                    and joint.audit.thinking_tokens(example["completion"]) >= route.THINK_MIN):
                examples.setdefault(tuple(example["completion"]), example)
    native = sorted(examples.values(),
                    key=lambda e: (len(e["completion"]), e["source_seed"]))[:2]
    assert len(native) == 2
    focused = dict(plan, final_compound_id_weight=128., stated_thinking_choice_weight=64.)
    reinforced = [joint.sequential.weighted_native(e, choice, target, focused) for e in native]
    batches = [[e, *batch] for e, batch in zip(reinforced * 2, batches)]
    assert all(sum(len(e["input_ids"])+len(e["completion"]) for e in batch) < 88_000
               for batch in batches)
    rl.save(OUT / "preflight.json", dict(checkpoint=checkpoint, route=plan["actions"], target=target,
            focused_seeds=[e["source_seed"] for e in reinforced], final_id_weight=128.,
            thought_id_weight=64., passes=1, batch_count=len(batches)))
    return row, graph, plan, checkpoint, choice, batches


async def run(row, graph, plan, checkpoint, choice, batches):
    started = time.monotonic()
    route.status("checking-capacity", verified=22)
    await rl.requirement_checks(1, check_training=True)
    service = tinker.ServiceClient(display_name="RORgamma assay 2 retention rehearsal")
    success = False
    try:
        route.status("restoring-joint-replay", verified=22)
        trainer = await rl.wait(service.create_training_client_from_state_with_optimizer(checkpoint))
        model = trainer.get_info()
        assert model.model_data.model_name == rl.FREE_MODEL
        for index, batch in enumerate(batches, 1):
            route.status("focused-rehearsal", update=index, updates=len(batches))
            await route.optimize(trainer, batch, OUT / f"update-{index:02d}", joint.sequential.LR)
        sampler, version = await joint.sequential.publish(trainer, 22, len(batches))
        route.status("checking-assay-2", updates=len(batches))
        target = plan["actions"][1]
        rows = await rl.collect(sampler, choice, list(range(SEED, SEED+4)), version, OUT / "assay-02")
        gate = dict(hits=sum(route.qualifies(r, target) for r in rows),
                    choices=[r["picked"] for r in rows], trials=len(rows))
        rl.save(OUT / "gate.json", gate)
        route.status("testing-free-rollouts", updates=len(batches), assay_2=gate)
        runs = await route.rollout(sampler, version, row, graph, [SEED+100, SEED+200], "free", plan)
        candidate = await rl.wait(trainer.save_state("ror-gamma-assay2-rehearsal", ttl_seconds=rl.TTL))
        rl.save(OUT / "report.json", dict(source=checkpoint, checkpoint=candidate.path, gate=gate,
                                       free_rollouts=runs, seconds=time.monotonic()-started))
        route.status("complete", updates=len(batches))
        success = True
    finally:
        await asyncio.wait_for(service.close("success" if success else "errored"), 30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    with (OUT / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not (OUT / "report.json").exists():
            inputs = prepare()
            if args.run:
                try:
                    asyncio.run(run(*inputs))
                except Exception as error:
                    route.status("interrupted", error_type=type(error).__name__, reason=str(error))
                    raise
