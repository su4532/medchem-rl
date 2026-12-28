"""Continue supervised replay with extra weight on uncertain assay choices."""
import argparse
import asyncio
import fcntl
import math
import re
import statistics
import time

import route_assay_number as numbered
import route_finish_rollouts as evaluation

route, rl, tinker, sequential = numbered.route, numbered.rl, numbered.tinker, numbered.sequential
OUT = numbered.OUT / "reinforced-ids"
SEED = 838000000
MAX_UPDATES = 24
INTERVAL = 8


def prepare():
    row, graph, plan, *_ = numbered.prior.prepare()
    report = rl.read(numbered.OUT/"report.json")
    recorded = rl.read(evaluation.OUT/"report.json")["numbered_cooler"]
    assert recorded["on_route"] == recorded["valid_reasoning_turns"] == 18
    episode = rl.Episode(row, graph)
    history = []
    for index, turn in enumerate(recorded["measured"], 1):
        folder = evaluation.OUT/"numbered-cooler"/f"assay-{index:02d}"
        reused = folder/"reused.json"
        if reused.exists():
            source = rl.read(reused)
            path = source["source"]
            assert rl.digest(path) == source["sha256"]
            sample = rl.read(path)
        else:
            sample = rl.read(folder/f"attempt-{turn['attempt']}"/f"{turn['seed']}.json")
        obs = route.observation(episode)
        choice = numbered.choice_for(obs, plan["elites"], True)
        assert turn["attempt"] == 1 and choice.ids == sample["input_ids"] and turn["compound"] == sample["picked"]
        action = rl.parse(sample["text"])
        example = route.training_example(choice, sample, choice)
        history.append(dict(action=action, observation=obs, example=example))
        episode.step(action)
    prefix = [step["action"]["compound_id"] for step in history]
    assert set(prefix).issubset(plan["actions"]) and episode.score()["elite_recovered"] == 12
    receipt = dict(source=report["checkpoint"], actual_prefix=prefix, screen_seed=recorded["seed"],
                   max_updates=MAX_UPDATES, code_sha256=rl.digest(__file__), learning_rate=1e-4,
                   rehearsal="all 22 states in every update, weighted by the preceding thought ID loss")
    return row, graph, plan, episode, history, receipt


async def complete_demonstrations(sampler, version, episode, history, plan):
    needed = set(plan["actions"]) - {entry["action"]["compound_id"] for entry in history}
    while needed:
        step = len(history)+1
        route.status("collecting-final-demonstrations", assay=step, prefix=len(history))
        observation = route.observation(episode)
        choice = numbered.choice_for(observation, plan["elites"], True)
        permitted = sorted(needed.intersection(choice.legal), key=plan["actions"].index)
        assert permitted
        folder = OUT/f"demonstration-{step:02d}"
        seed = SEED + 1000*step
        draws = await rl.collect(sampler, choice, [seed, seed+1, seed+2], version, folder/"unprefilled")
        good = [sample for sample in draws if sample["picked"] in permitted
                and evaluation.record_for(sample, step, 1)["has_reasoning_text"]]
        if good:
            sample = good[0]
            example = route.training_example(choice, sample, choice)
        else:
            target = permitted[0]
            writer = numbered.choice_for(observation, plan["elites"], True)
            audit = numbered.audit
            cue = [audit.MODEL, audit.THINK] + writer.renderer.tokenizer.encode_ordinary(
                f"I will assay compound {target}. ")
            sequential.add_prefill(writer, cue)
            drawn = await rl.collect(sampler, writer, list(range(seed+20,seed+26)), version, folder/"seeded-thinking")
            usable = [sample for sample in drawn
                      if sample["picked"] == target and numbered.audit.thinking_tokens(cue+sample["output_ids"]) > 9]
            if not usable:
                raise RuntimeError(f"No valid native training rationale for assay {step}")
            sample = usable[0]
            example = dict(route.training_example(choice, sample, writer), training_thought_seeded=True)
        action = rl.parse(sample["text"])
        episode.step(action)
        needed.remove(action["compound_id"])
        history.append(dict(action=action, observation=observation, example=example))
        rl.save(OUT/"complete-history.json", dict(history=history, score=episode.score()))
    assert len(history) == 22 and episode.score()["elite_recovered"] == 16


def make_batches(history, plan):
    audit = numbered.audit
    batches = [[] for _ in range(4)]
    for index, entry in enumerate(history):
        choice = numbered.choice_for(entry["observation"], plan["elites"], True)
        assert choice.ids == entry["example"]["input_ids"]
        target = entry["action"]["compound_id"]
        tokenizer = choice.renderer.tokenizer
        cue = f"I will assay compound {target}. "
        cues = tokenizer.encode_ordinary(cue)
        original = entry["example"]["completion"]
        output = original if original[2:2+len(cues)] == cues else original[:2]+cues+original[2:]
        assert choice.score(dict(tokens=output, stop_reason="stop"))["picked"] == target
        end = output.index(audit.END, 2)
        assert output[:2] == [audit.MODEL, audit.THINK] and output[end:end+3] == [audit.END, audit.MODEL, numbered.TEXT]
        raw_model_answer = output[end+3:]
        key = re.search(r'"compound_id"\s*:\s*(' + str(target) + r')\b', tokenizer.decode(raw_model_answer))
        assert key
        digit = cue.index(str(target))
        thought = [i+2 for i in numbered.label_positions(tokenizer, cues, (digit,digit+len(str(target))))]
        answer = [i+end+3 for i in numbered.label_positions(tokenizer, raw_model_answer, key.span(1))]
        assert thought and answer
        weights = [1.] * len(output)
        for pos in (0,1,end,end+1,end+2,len(output)-2,len(output)-1):
            weights[pos] = 48.
        for pos in thought+answer:
            weights[pos] = 256.
        scale = 640./sum(weights)
        tokens = choice.ids + output
        offset = len(choice.ids)-1
        datum = tinker.Datum(model_input=tinker.ModelInput.from_ints(tokens[:-1]),
            loss_fn_inputs={"target_tokens": tokens[1:], "weights": [0.]*offset + [w*scale for w in weights]})
        batches[index % len(batches)].append((index+1,datum,[offset+i for i in thought],[offset+i for i in answer]))
    return batches


def reweighted(chunk, previous):
    data = []
    for index, datum, _, _ in chunk:
        weight = 0.75 + min(2.25, previous[index])
        inputs = dict(datum.loss_fn_inputs)
        inputs["weights"] = [w*weight for w in inputs["weights"].tolist()]
        data.append(tinker.Datum(model_input=datum.model_input, loss_fn_inputs=inputs))
    return data


async def test(sampler, version, row, graph, plan, update, category, seed, with_number, temperature):
    old = rl.C["temperature"]
    try:
        rl.C["temperature"] = temperature
        return await evaluation.rollout(sampler, version, row, graph, plan, seed,
                                        OUT/f"dose-{update:02d}"/category, with_number)
    finally:
        rl.C["temperature"] = old


async def run(row, graph, plan, episode, history, record):
    started = time.monotonic()
    route.OUT = OUT
    await rl.requirement_checks(2, check_training=True)
    service = tinker.ServiceClient(display_name="RORgamma supervised replay on uncertain assay choices")
    success = False
    try:
        route.status("restoring-numbered-assay-checkpoint")
        trainer = await rl.wait(service.create_training_client_from_state_with_optimizer(record["source"]))
        assert trainer.get_info().model_data.model_name == rl.FREE_MODEL
        sampler, version = await sequential.publish(trainer, len(history), 0)
        await complete_demonstrations(sampler, version, episode, history, plan)
        plan["actions"] = [entry["action"]["compound_id"] for entry in history]
        batches = make_batches(history, plan)
        previous = {i: 1. for i in range(1,len(history)+1)}
        config = sequential.sft.C
        adam = tinker.AdamParams(learning_rate=record["learning_rate"], beta1=config["adam_beta1"],
                  beta2=config["adam_beta2"], eps=config["adam_eps"], weight_decay=config["weight_decay"],
                  grad_clip_norm=config["grad_clip_norm"])
        staged = []
        best = None
        for update in range(1, MAX_UPDATES+1):
            if (OUT/"STOP").exists():
                raise RuntimeError("Paused by request")
            route.status("training-assay-choices", update=update, max_updates=MAX_UPDATES,
                         previous_thought_id_nll=statistics.mean(previous.values()))
            submitted = [trainer.forward_backward(reweighted(chunk, previous), loss_fn="cross_entropy")
                         for chunk in batches]
            results = await asyncio.gather(*(rl.wait(f) for f in submitted))
            by_step = {}
            for chunk, result in zip(batches, results, strict=True):
                for example, output in zip(chunk, result.loss_fn_outputs, strict=True):
                    index, _, start, _ = example
                    logps = output["logprobs"].tolist()
                    by_step[index] = -sum(logps[p] for p in start)/len(start)
            if len(by_step) != 22 or not all(map(math.isfinite,by_step.values())):
                raise RuntimeError("Invalid per-assay likelihoods")
            result = await rl.wait(trainer.optim_step(adam))
            norm = result.metrics["unclipped_grad_l2:mean"]
            if not math.isfinite(norm) or norm <= 0:
                raise RuntimeError("Invalid SFT gradient")
            previous = by_step
            rl.save(OUT/f"update-{update:02d}"/"optimizer.json", dict(gradient_norm=norm,
                    mean_thought_id_nll=statistics.mean(by_step.values()), max_thought_id_nll=max(by_step.values()),
                    by_assay=by_step))
            if update % INTERVAL:
                continue
            latest = await rl.wait(trainer.save_state("ror-gamma-reinforced-assay-ids-latest", overwrite=True,
                                                       ttl_seconds=rl.TTL))
            sampler, version = await sequential.publish(trainer, 22, update)
            route.status("checking-from-start", update=update, max_updates=MAX_UPDATES, latest=latest.path)
            screening = await test(sampler, version, row, graph, plan, update, "cooler-screen",
                                   record["screen_seed"], True, 0.2)
            if best is None or (screening["on_route"], screening["valid_reasoning_turns"]) > best["quality"]:
                saved = await rl.wait(trainer.save_state("ror-gamma-reinforced-assay-ids-best", overwrite=True,
                                                         ttl_seconds=rl.TTL))
                best = dict(checkpoint=saved.path, quality=(screening["on_route"],screening["valid_reasoning_turns"]),
                            update=update)
            entry = dict(update=update, screening=screening, best=best)
            staged.append(entry)
            rl.save(OUT/"staged-results.json", staged)
            if screening["on_route"] == 22 and screening["valid_reasoning_turns"] == 22:
                break
        if best["update"] != update:
            # Evaluate the best-screening weights with fresh seeds through a sampler checkpoint.
            restored = await rl.wait(trainer.load_state(best["checkpoint"]))
            assert restored is not None
            sampler, version = await sequential.publish(trainer, 22, best["update"])
        route.status("confirming-best-checkpoint", update=best["update"])
        temperature = rl.C["temperature"]
        paired = await asyncio.gather(
            evaluation.rollout(sampler, version, row, graph, plan, SEED+902000, OUT/"fresh-numbered", True),
            evaluation.rollout(sampler, version, row, graph, plan, SEED+902000, OUT/"fresh-original", False))
        fresh_cooler = await test(sampler, version, row, graph, plan, best["update"], "cooler-confirmation",
                                  SEED+903000, True, 0.2)
        rl.save(OUT/"report.json", dict(source=record["source"], checkpoint=best["checkpoint"], selected_update=best["update"],
                staged=staged, standard_temperature=temperature, fresh_numbered=paired[0], fresh_original=paired[1],
                fresh_cooler=fresh_cooler, seconds=time.monotonic()-started))
        route.status("complete", update=best["update"])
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
        route.OUT = OUT
        try:
            asyncio.run(run(*inputs))
        except Exception as error:
            route.status("interrupted", error_type=type(error).__name__, reason=str(error))
            raise


if __name__ == "__main__":
    main()
