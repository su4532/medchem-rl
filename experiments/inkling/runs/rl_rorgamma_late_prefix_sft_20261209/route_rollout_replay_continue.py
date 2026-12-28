"""Continue from the longest unprompted trajectory inside the verified optimal set."""
import argparse
import asyncio
import fcntl
import time

import route_rollout_replay as prior

route, rl, tinker, sequential = prior.route, prior.rl, prior.tinker, prior.sequential
SOURCE = prior.OUT
OUT = SOURCE / "continued"
SEED = 832600000
NAME = "ror-gamma-generated-route"


def prepare():
    row, graph, plan, original, _, _ = prior.prepare()
    report = rl.read(SOURCE / "report.json")
    best = max(report["checks"], key=lambda trial: trial["optimal_prefix"])
    score = best["optimal_prefix"]
    assert score == 13 and best["score"]["elite_recovered"] == 9
    history = []
    episode = rl.Episode(row, graph)
    allowed = set(plan["actions"])
    seed = best["seed"]
    for index in range(score):
        folder = SOURCE / "from-start" / str(seed) / f"assay-{index+1:02d}"
        sample = rl.read(folder / f"{seed+index}.json")
        obs = route.observation(episode)
        plain = route.choice_for(obs, plan["elites"])
        assert sample["input_ids"] == plain.ids and not plain.prefill
        assert prior.valid_target(sample, allowed)
        action = rl.parse(sample["text"])
        history.append(dict(action=action, observation=obs, example=route.training_example(plain, sample, plain)))
        episode.step(action)
        allowed.remove(sample["picked"])
    assert episode.score()["elite_recovered"] == 9
    preflight = dict(checkpoint=report["checkpoint"], accepted_prefix=[h["action"]["compound_id"] for h in history],
                     source_rollout_seed=seed, code_sha256=rl.digest(__file__),
                     source_updates=report["updates"])
    return row, graph, plan, original, episode, history, preflight


async def run(row, graph, plan, original, episode, history, preflight):
    started = time.monotonic()
    prior.OUT, prior.SEED, route.OUT = OUT, SEED, OUT
    await rl.requirement_checks(1, check_training=True)
    service = tinker.ServiceClient(display_name="RORgamma continuing generated-history rehearsal")
    success = False
    try:
        route.status("restoring-rollout-history", prefix=len(history))
        trainer = await rl.wait(service.create_training_client_from_state_with_optimizer(preflight["checkpoint"]))
        assert trainer.get_info().model_data.model_name == rl.FREE_MODEL
        updates = 0
        sampler, version = await sequential.publish(trainer, len(history), updates)
        while len(history) < len(plan["actions"]):
            if (OUT / "STOP").exists():
                raise RuntimeError("Paused by request")
            result, sampler, version, updates = await prior.next_move(
                trainer, sampler, version, episode, original["passed"], history, plan, updates)
            if result is None:
                break
            episode.step(result["action"])
            history.append(result)
            rl.save(OUT / "history.json", dict(steps=history, updates=updates, score=episode.score()))
            if len(history) % 4 == 0:
                saved = await rl.wait(trainer.save_state(NAME, overwrite=True, ttl_seconds=rl.TTL))
                rl.save(OUT / "checkpoint.json", dict(checkpoint=saved.path, prefix=len(history), updates=updates))
        saved = await rl.wait(trainer.save_state(NAME, overwrite=True, ttl_seconds=rl.TTL))
        route.status("testing-from-start", prefix=len(history), updates=updates)
        checks = await asyncio.gather(
            *(prior.free_check(sampler, version, row, graph, plan, SEED+offset) for offset in (901000, 902000, 903000)))
        previous_temperature = rl.C["temperature"]
        try:
            rl.C["temperature"] = 0.2
            route.status("testing-from-start-cooler", prefix=len(history), updates=updates)
            cooler = await prior.free_check(sampler, version, row, graph, plan, SEED+904000)
        finally:
            rl.C["temperature"] = previous_temperature
        rl.save(OUT / "report.json", dict(checkpoint=saved.path, source=preflight["checkpoint"],
                                       verified_prefix=len(history), route=[x["action"]["compound_id"] for x in history],
                                       updates=updates, routed_score=episode.score(), checks=checks, temperature_0_2=cooler,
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
        receipt = OUT / "preflight.json"
        if not args.run:
            rl.save(receipt, inputs[-1])
            return
        if rl.read(receipt) != inputs[-1]:
            raise RuntimeError("Offline preflight no longer matches")
        route.OUT = OUT
        try:
            asyncio.run(run(*inputs))
        except Exception as error:
            route.status("interrupted", error_type=type(error).__name__, reason=str(error))
            raise


if __name__ == "__main__":
    main()
