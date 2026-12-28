"""Teach the next assay at the start of a native thinking block."""
import argparse
import asyncio
import fcntl
import math
import time

import route_consolidate_generated as consolidated

prior, route, rl, tinker = consolidated.prior, consolidated.route, consolidated.rl, consolidated.tinker
sequential, audit = consolidated.sequential, consolidated.audit
OUT = consolidated.OUT / "commitment-replay"
SEED = 835900000
UPDATES = 4


def prepare():
    row, graph, plan, *_ = prior.prepare()
    report = rl.read(consolidated.OUT / "report.json")
    history = rl.read(consolidated.OUT / "history.json")["history"]
    route.OUT = prior.OUT = OUT
    checkpoint = report["requested_checkpoint"]
    ep = rl.Episode(row, graph)
    batches = [[] for _ in range(4)]
    for index, entry in enumerate(history):
        obs = route.observation(ep)
        assert entry["observation"] == obs
        choice = route.choice_for(obs, plan["elites"])
        target = entry["action"]["compound_id"]
        assert entry["example"]["input_ids"] == choice.ids and target in choice.legal
        original = entry["example"]["completion"]
        assert original[:2] == [audit.MODEL, audit.THINK]
        tokenizer = choice.renderer.tokenizer
        chosen = tokenizer.encode_ordinary(f"I will assay compound {target}. ")
        output = original if original[2:2+len(chosen)] == chosen else original[:2]+chosen+original[2:]
        scored = choice.score(dict(stop_reason="stop", tokens=output))
        assert scored["picked"] == target and audit.thinking_tokens(output) >= route.THINK_MIN
        base = route.shared.datum(choice.ids, output)
        raw = dict(input_ids=choice.ids, completion=output, weights=base.loss_fn_inputs["weights"].tolist())
        emphasized = sequential.weighted_native(raw, choice, target, dict(
            plan, final_compound_id_weight=96., stated_thinking_choice_weight=32.))
        weights = emphasized["weights"]
        start = len(choice.ids)+1
        weights[start:start+len(chosen)] = [48.] * len(chosen)
        scale = 640./sum(weights)
        ids = choice.ids + output
        batches[index % len(batches)].append(tinker.Datum(model_input=tinker.ModelInput.from_ints(ids[:-1]),
            loss_fn_inputs={"target_tokens": ids[1:], "weights": [w*scale for w in weights]}))
        ep.step(entry["action"])
    assert len(history) == 22 and ep.score()["elite_recovered"] == 16
    plan["actions"] = [entry["action"]["compound_id"] for entry in history]
    receipt = dict(checkpoint=checkpoint, route=plan["actions"], updates=UPDATES,
                   loss_weight_per_assay=640., accumulated_chunks=len(batches), learning_rate=2e-4,
                   code_sha256=rl.digest(__file__))
    return row, graph, plan, history, batches, receipt


async def probes(sampler, version, history, plan, update):
    subset = [0, 1, 8, 12, 16, 21]

    async def check(index):
        choice = route.choice_for(history[index]["observation"], plan["elites"])
        target = plan["actions"][index]
        seed = SEED + 10000*update + 10*index
        rows = await rl.collect(sampler, choice, [seed, seed+1], version, OUT/f"dose-{update}"/f"assay-{index+1:02d}")
        return dict(assay=index+1, target=target, choices=[r["picked"] for r in rows],
                    hits=sum(route.qualifies(r, target) for r in rows))

    return await asyncio.gather(*(check(i) for i in subset))


async def run(row, graph, plan, history, batches, record):
    started = time.monotonic()
    await rl.requirement_checks(1, check_training=True)
    service = tinker.ServiceClient(display_name="RORgamma replay with explicit choices in training thoughts")
    success = False
    try:
        route.status("restoring-best-from-start")
        trainer = await rl.wait(service.create_training_client_from_state(record["checkpoint"]))
        assert trainer.get_info().model_data.model_name == rl.FREE_MODEL
        config = sequential.sft.C
        adam = tinker.AdamParams(learning_rate=record["learning_rate"], beta1=config["adam_beta1"],
                  beta2=config["adam_beta2"], eps=config["adam_eps"], weight_decay=config["weight_decay"],
                  grad_clip_norm=config["grad_clip_norm"])
        evaluations = []
        for update in range(1, UPDATES+1):
            if (OUT / "STOP").exists():
                raise RuntimeError("Paused by request")
            route.status("accumulating-route-gradient", update=update, updates=UPDATES)
            futures = [trainer.forward_backward(batch, loss_fn="cross_entropy") for batch in batches]
            results = await asyncio.gather(*(rl.wait(future) for future in futures))
            losses = [r.metrics["loss:sum"] for r in results]
            if not all(map(math.isfinite, losses)):
                raise RuntimeError("Nonfinite joint loss")
            change = await rl.wait(trainer.optim_step(adam))
            norm = change.metrics["unclipped_grad_l2:mean"]
            if not math.isfinite(norm) or norm <= 0:
                raise RuntimeError("Invalid joint gradient")
            rl.save(OUT/f"update-{update}"/"optimizer.json", dict(chunk_losses=losses, gradient_norm=norm))
            if update in (2, UPDATES):
                route.status("checking-retention", update=update)
                sampler, version = await sequential.publish(trainer, 22, update)
                gate = await probes(sampler, version, history, plan, update)
                evaluations.append(dict(update=update, gate=gate))
                rl.save(OUT/"gates.json", evaluations)
        saved = await rl.wait(trainer.save_state("ror-gamma-choice-first-thinking", ttl_seconds=rl.TTL))
        route.status("checking-from-start", updates=UPDATES)
        rollouts = await asyncio.gather(
            *(prior.free_check(sampler, version, row, graph, plan, SEED+offset) for offset in (901000, 902000)))
        temperature = rl.C["temperature"]
        try:
            rl.C["temperature"] = 0.2
            cooler = await prior.free_check(sampler, version, row, graph, plan, SEED+903000)
        finally:
            rl.C["temperature"] = temperature
        rl.save(OUT/"report.json", dict(checkpoint=saved.path, source=record["checkpoint"], probes=evaluations,
                rollouts=rollouts, temperature_0_2=cooler, seconds=time.monotonic()-started))
        route.status("complete", updates=UPDATES)
        success = True
    finally:
        await asyncio.wait_for(service.close("success" if success else "errored"), 30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    with (OUT/"run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (OUT/"report.json").exists():
            return
        inputs = prepare()
        receipt = OUT/"preflight.json"
        if not args.run:
            rl.save(receipt, inputs[-1])
            return
        if rl.read(receipt) != inputs[-1]:
            raise RuntimeError("Offline preflight no longer matches")
        try:
            asyncio.run(run(*inputs))
        except Exception as error:
            route.status("interrupted", error_type=type(error).__name__, reason=str(error))
            raise


if __name__ == "__main__":
    main()
