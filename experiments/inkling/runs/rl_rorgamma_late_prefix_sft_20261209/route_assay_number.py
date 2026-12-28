"""Train the optimum with an explicit, label-free assay number in the prompt."""
import argparse
import asyncio
import fcntl
import math
import re
import time

import route_commitment_replay as previous

consolidated, prior, route, rl = previous.consolidated, previous.prior, previous.route, previous.rl
tinker, sequential, audit = previous.tinker, previous.sequential, previous.audit
OUT = consolidated.OUT / "assay-number"
SEED = 837100000
UPDATES = 8
TEXT = 200004


def choice_for(observation, elites, with_number):
    choice = route.choice_for(observation, elites)
    if not with_number:
        return choice
    # measurements_used includes the starting measurement, which is not a new assay.
    number = observation["measurements_used"]
    budget = observation["total_measurements_allowed"] - 1
    note = (f"\n\nNext assay number: {number:02d} of {budget}. Select one unmeasured compound from "
            "available_choices. Finish thinking, then put the single JSON assay action in the final response.")
    system, user = choice.messages
    choice.messages = [system, dict(user, content=user["content"] + note)]
    native = sequential.sft.chat.MessageList.from_openai_chat_dicts(choice.messages)
    spans, choice.parser = choice.renderer.render_for_completion(native)
    choice.prompt = sequential.sft.token_spans_to_tinker_model_input(spans)
    choice.ids = choice.prompt.to_ints()
    decoded = choice.renderer.tokenizer.decode(choice.ids)
    assert all(message["content"] in decoded for message in choice.messages)
    assert not choice.prefill and len(choice.ids)+route.CAP <= sequential.sft.C["max_sequence_tokens"]
    return choice


def label_positions(tokenizer, tokens, span):
    matched = []
    previous_end = 0
    for index in range(len(tokens)):
        end = len(tokenizer.decode(tokens[:index+1]))
        if end > span[0] and previous_end < span[1]:
            matched.append(index)
        if end >= span[1]:
            break
        previous_end = end
    return matched


def datum_for(choice, entry):
    target = entry["action"]["compound_id"]
    original = entry["example"]["completion"]
    tokenizer = choice.renderer.tokenizer
    cue = f"I will assay compound {target}. "
    cue_ids = tokenizer.encode_ordinary(cue)
    existing = original[2:2+len(cue_ids)] == cue_ids
    completion = original if existing else original[:2]+cue_ids+original[2:]
    native = choice.score(dict(tokens=completion, stop_reason="stop"))
    assert native["picked"] == target and audit.thinking_tokens(completion) >= route.THINK_MIN
    close = completion.index(audit.END, 2)
    assert completion[:2] == [audit.MODEL, audit.THINK]
    assert completion[close:close+3] == [audit.END, audit.MODEL, TEXT]
    assert completion[-2:] == [audit.END, audit.STOP]
    final = completion[close+3:]
    json_id = re.search(r'"compound_id"\s*:\s*(' + str(target) + r')\b', tokenizer.decode(final))
    assert json_id
    thought_digit = cue.index(str(target))
    thought_positions = [i+2 for i in label_positions(tokenizer, cue_ids, (thought_digit, thought_digit+len(str(target))))]
    answer_positions = [i+close+3 for i in label_positions(tokenizer, final, json_id.span(1))]
    assert thought_positions and answer_positions
    weights = [1.] * len(completion)
    for pos in [0, 1, close, close+1, close+2, len(completion)-2, len(completion)-1]:
        weights[pos] = 48.
    for pos in thought_positions+answer_positions:
        weights[pos] = 256.
    scale = 640./sum(weights)
    ids = choice.ids + completion
    offset = len(choice.ids)-1
    datum = tinker.Datum(model_input=tinker.ModelInput.from_ints(ids[:-1]),
        loss_fn_inputs={"target_tokens": ids[1:], "weights": [0.]*offset + [w*scale for w in weights]})
    return datum, [offset+i for i in thought_positions], [offset+i for i in answer_positions]


def prepare():
    row, graph, plan, *_ = prior.prepare()
    consolidation = rl.read(consolidated.OUT/"report.json")
    history = rl.read(consolidated.OUT/"history.json")["history"]
    episode = rl.Episode(row, graph)
    buckets = [[] for _ in range(4)]
    for index, entry in enumerate(history):
        obs = route.observation(episode)
        assert obs == entry["observation"]
        indexed = choice_for(obs, plan["elites"], True)
        candidate = entry["action"]["compound_id"]
        assert candidate in indexed.legal and indexed.ids != entry["example"]["input_ids"]
        buckets[index % len(buckets)].append((index+1, *datum_for(indexed, entry)))
        episode.step(entry["action"])
    assert len(history) == 22 and episode.score()["elite_recovered"] == 16
    plan["actions"] = [entry["action"]["compound_id"] for entry in history]
    record = dict(checkpoint=consolidation["requested_checkpoint"], ordered_route=plan["actions"],
                  code_sha256=rl.digest(__file__), updates=UPDATES, learning_rate=1e-4,
                  prompt_change="assay ordinal and final-response instruction derived from public state")
    return row, graph, plan, history, buckets, record


async def trial(sampler, version, row, graph, plan, seed, name, numbered):
    episode = rl.Episode(row, graph)
    allowed = set(plan["actions"])
    records = []
    folder = OUT/"rollouts"/name/str(seed)
    for step in range(1, len(plan["actions"])+1):
        choice = choice_for(route.observation(episode), plan["elites"], numbered)
        sample, = await rl.collect(sampler, choice, [seed+step], version, folder/f"assay-{step:02d}")
        good = prior.valid_target(sample, allowed)
        records.append(dict(assay=step, compound=sample["picked"], qualified=good,
                            thinking_tokens=audit.thinking_tokens(sample["output_ids"]), failure=sample["failure"]))
        if not good:
            break
        episode.step(rl.parse(sample["text"]))
        allowed.remove(sample["picked"])
    result = dict(seed=seed, indexed=numbered, on_route=len(episode.measured)-1,
                  score=episode.score(), records=records)
    rl.save(folder/"summary.json", result)
    return result


async def gates(sampler, version, history, plan, update):
    limit = asyncio.Semaphore(6)

    async def one(index, entry):
        async with limit:
            choice = choice_for(entry["observation"], plan["elites"], True)
            target = entry["action"]["compound_id"]
            seed = SEED + 1000*update + index
            observations, = await rl.collect(sampler, choice, [seed], version,
                                             OUT/f"dose-{update}"/f"assay-{index+1:02d}")
            return dict(assay=index+1, target=target, choice=observations["picked"],
                        passed=route.qualifies(observations, target), failure=observations["failure"])

    return await asyncio.gather(*(one(i, e) for i,e in enumerate(history)))


async def run(row, graph, plan, history, batches, record):
    started = time.monotonic()
    route.OUT = OUT
    capacity = await rl.requirement_checks(1, check_training=True)
    rl.save(OUT/"capacity.json", capacity)
    service = tinker.ServiceClient(display_name="RORgamma explicit assay-number SFT")
    success = False
    try:
        route.status("restoring-best-from-start")
        trainer = await rl.wait(service.create_training_client_from_state(record["checkpoint"]))
        assert trainer.get_info().model_data.model_name == rl.FREE_MODEL
        config = sequential.sft.C
        adam = tinker.AdamParams(learning_rate=record["learning_rate"], beta1=config["adam_beta1"],
                  beta2=config["adam_beta2"], eps=config["adam_eps"], weight_decay=config["weight_decay"],
                  grad_clip_norm=config["grad_clip_norm"])
        sampler, version = await sequential.publish(trainer, 22, 0)
        route.status("checking-numbered-prompt-before-sft")
        baseline_task = asyncio.create_task(trial(sampler, version, row, graph, plan, SEED+901000, "baseline", True))
        try:
            checks = []
            for update in range(1, UPDATES+1):
                if (OUT/"STOP").exists():
                    raise RuntimeError("Paused by request")
                route.status("training-numbered-prompt", update=update, updates=UPDATES)
                futures = [trainer.forward_backward([e[1] for e in chunk], loss_fn="cross_entropy") for chunk in batches]
                results = await asyncio.gather(*(rl.wait(f) for f in futures))
                losses = [r.metrics["loss:sum"] for r in results]
                if not all(map(math.isfinite, losses)):
                    raise RuntimeError("Nonfinite SFT loss")
                per_assay = []
                for chunk, result in zip(batches, results, strict=True):
                    for example, output in zip(chunk, result.loss_fn_outputs, strict=True):
                        index, _, thought, answer = example
                        logps = output["logprobs"].tolist()
                        nll = lambda positions: -sum(logps[p] for p in positions)/len(positions)
                        per_assay.append(dict(assay=index, thinking_id_nll=nll(thought), final_id_nll=nll(answer)))
                change = await rl.wait(trainer.optim_step(adam))
                norm = change.metrics["unclipped_grad_l2:mean"]
                if not math.isfinite(norm) or norm <= 0:
                    raise RuntimeError("Invalid SFT gradient")
                rl.save(OUT/f"update-{update:02d}"/"optimizer.json",
                        dict(losses=losses, norm=norm, per_assay=sorted(per_assay,key=lambda x:x["assay"])))
                if update in (4, UPDATES):
                    sampler, version = await sequential.publish(trainer, 22, update)
                    route.status("checking-all-assays", update=update)
                    verdicts = await gates(sampler, version, history, plan, update)
                    checks.append(dict(update=update, verdicts=verdicts))
                    rl.save(OUT/"gates.json", checks)
            baseline = await baseline_task
        finally:
            if not baseline_task.done():
                baseline_task.cancel()
                await asyncio.gather(baseline_task, return_exceptions=True)
        saved = await rl.wait(trainer.save_state("ror-gamma-numbered-assay", ttl_seconds=rl.TTL))
        route.status("checking-from-start", updates=UPDATES)
        number, original = await asyncio.gather(
            trial(sampler, version, row, graph, plan, SEED+901000, "numbered", True),
            trial(sampler, version, row, graph, plan, SEED+901000, "original", False))
        previous_temperature = rl.C["temperature"]
        try:
            rl.C["temperature"] = 0.2
            cooler = await trial(sampler, version, row, graph, plan, SEED+902000, "numbered-cooler", True)
        finally:
            rl.C["temperature"] = previous_temperature
        rl.save(OUT/"report.json", dict(checkpoint=saved.path, source=record["checkpoint"], checked=checks,
                baseline=baseline, numbered=number, original=original, numbered_cooler=cooler,
                seconds=time.monotonic()-started))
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
        route.OUT = OUT
        try:
            asyncio.run(run(*inputs))
        except Exception as error:
            route.status("interrupted", error_type=type(error).__name__, reason=str(error))
            raise


if __name__ == "__main__":
    main()
