"""Confirm the saved 22-assay checkpoint on fresh seeds without training."""
import asyncio
import fcntl
import time

import route_reinforce_assay_ids as trained

route, rl, tinker, sequential = trained.route, trained.rl, trained.tinker, trained.sequential
OUT = trained.OUT / "fresh-confirmation"
SEEDS = (839100000, 839200000)


def prepare():
    row, graph, plan, *_ = trained.numbered.prior.prepare()
    staged = rl.read(trained.OUT/"staged-results.json")
    winner = staged[-1]["best"]
    screen = staged[-1]["screening"]
    assert screen["on_route"] == screen["valid_reasoning_turns"] == 22
    assert screen["score"]["elite_recovered"] == 16 and screen["temperature"] == 0.2
    assert screen["seed"] not in SEEDS
    return row, graph, plan, winner["checkpoint"]


async def run(row, graph, plan, checkpoint):
    started = time.monotonic()
    route.OUT = OUT
    rest = tinker.RestClient()
    run_id = checkpoint.split("://",1)[1].split("/",1)[0]
    listed = await rl.wait(rest.list_checkpoints(run_id))
    matches = [item for item in listed.checkpoints if item.tinker_path == checkpoint]
    assert len(matches) == 1 and matches[0].base_model == rl.FREE_MODEL
    rl.save(OUT/"checkpoint.json", matches[0].model_dump(mode="json"))
    await rl.requirement_checks(0, check_training=True)
    service = tinker.ServiceClient(display_name="RORgamma fresh 22-assay confirmation")
    success = False
    try:
        route.status("loading-saved-checkpoint")
        restored = await rl.wait(service.create_training_client_from_state(checkpoint))
        assert restored.get_info().model_data.model_name == rl.FREE_MODEL
        sampler = await rl.wait(restored.save_weights_and_get_sampling_client())
        old = rl.C["temperature"]
        try:
            rl.C["temperature"] = 0.2
            route.status("checking-fresh-seeds", temperature=0.2)
            checks = await asyncio.gather(
                *(trained.evaluation.rollout(sampler, checkpoint, row, graph, plan, seed,
                                            OUT/"numbered"/str(seed), True) for seed in SEEDS),
                trained.evaluation.rollout(sampler, checkpoint, row, graph, plan, SEEDS[0], OUT/"original", False))
        finally:
            rl.C["temperature"] = old
        rl.save(OUT/"report.json", dict(checkpoint=checkpoint, numbered=checks[:2], original=checks[2],
                seconds=time.monotonic()-started))
        route.status("complete")
        success = True
    finally:
        await asyncio.wait_for(service.close("success" if success else "errored"), 30)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with (OUT/"run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not (OUT/"report.json").exists():
            route.OUT = OUT
            try:
                asyncio.run(run(*prepare()))
            except Exception as error:
                route.OUT = OUT
                route.status("interrupted", error_type=type(error).__name__, reason=str(error))
                raise
