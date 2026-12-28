"""Teach each assay action, then reinforce two independently chosen thinking traces."""
import argparse
import asyncio
from collections import Counter
import fcntl
import re
import time

import train_perfect_route as route

rl, sft, tinker, audit = route.rl, route.sft, route.tinker, route.audit
OUT = sft.OUT / "perfect-route-two-stage"
SEED = 829800000
LR = 1e-4
THINK_BATCH = 6
MAX_ACTION_UPDATES = 6
MAX_CYCLES = 3


def setup():
    row, graph, previous = route.read_inputs()
    for field in ("learning_rate", "visible_answer_loss_weight", "thinking_decision_weight", "thinking_supervision",
                  "trace_examples_per_step", "max_updates_per_step"):
        previous.pop(field)
    plan = dict(previous, code_sha256=rl.digest(__file__), seed_base=SEED,
                action_effort=0., action_learning_rate=LR, trace_learning_rate=LR,
                stages="prefilled action and rationale SFT; two separately trained native thinking traces",
                max_action_updates=MAX_ACTION_UPDATES, max_cycles=MAX_CYCLES,
                mask_direct_answer_channel=True, thinking_marker_weight=16., thinking_repair_updates=3,
                final_compound_id_weight=32., stated_thinking_choice_weight=12.,
                final_step_thinking_sampling_efforts=[0., .05], final_step_action_prompt_efforts=[0., .05],
                final_step_reasoning_excerpt=True,
                order_policy="select from legal unmeasured members of the verified minimum-assay set")
    route.OUT = OUT
    route.SEED = SEED+500000
    return row, graph, plan


def for_effort(obs, elites, effort, prefill):
    return sft.Choice(dict(observation=obs, eligible_elites=elites), effort, prefill)


def add_prefill(choice, suffix):
    choice.prefill = choice.prefill + suffix
    choice.ids = choice.ids + suffix
    choice.prompt = tinker.ModelInput.from_ints(choice.ids)
    return choice


def action_writer(obs, target, plan):
    writer = for_effort(obs, plan["elites"], 0., True)
    prefix = sft.completion(dict(action="assay", compound_id=target, rationale=""))[:-2]
    assert prefix.endswith('"rationale":"')
    return add_prefill(writer, writer.renderer.tokenizer.encode_ordinary(prefix))


def answer_example(choice, sample, emphasis):
    action = rl.parse(sample["text"])
    tokens, weights = choice.render_answer(sft.completion(action))
    assert tokens[:len(choice.ids)] == choice.ids and not any(weights[:len(choice.ids)])
    assert choice.score(dict(tokens=tokens[len(choice.ids):], stop_reason="stop"))["picked"] == sample["picked"]
    if emphasis > 1:
        answer_prefix = sft.completion(dict(action=action["action"], compound_id=action["compound_id"], rationale=""))[:-2]
        first_fields = [audit.MODEL, 200004] + choice.renderer.tokenizer.encode_ordinary(answer_prefix)
        offset = len(choice.ids)
        for index, token in enumerate(first_fields):
            if tokens[offset+index] != token:
                break
            weights[offset+index] = float(emphasis)
    assert tokens[len(choice.ids):len(choice.ids)+2] == [audit.MODEL, 200004]
    weights[len(choice.ids):len(choice.ids)+2] = [0., 0.]
    raw = dict(input_ids=choice.ids, completion=tokens[len(choice.ids):], weights=weights[1:],
               source_seed=sample["seed"])
    return emphasize_choice(raw, choice, sample["picked"], max(8., 2.*emphasis), 0.)


async def from_start(sampler, version, row, graph, plan):
    receipt = OUT / "from-start-baseline.json"
    if receipt.exists():
        return rl.read(receipt)
    ep = rl.Episode(row, graph)
    choices = []
    for index, target in enumerate(plan["actions"]):
        route.status("checking-original-start", step=index+1, verified=0)
        choice = route.choice_for(route.observation(ep), plan["elites"])
        observed, = await rl.collect(sampler, choice, [SEED+index], version,
                                     OUT / "from-start-baseline" / f"step-{index+1:02d}")
        matched = route.qualifies(observed, target)
        choices.append(dict(step=index+1, expected=target, observed=observed["picked"],
                            thinking_tokens=audit.thinking_tokens(observed["output_ids"]), passed=matched,
                            failure=observed["failure"]))
        if observed["picked"] is not None:
            ep.step(rl.parse(observed["text"]))
        if not matched:
            break
    result = dict(prefix_passed=sum(r["passed"] for r in choices), choices=choices, score=ep.score())
    rl.save(receipt, result)
    return result


async def write_answers(sampler, version, obs, target, plan, folder, seed):
    writer = action_writer(obs, target, plan)
    for batch in range(3):
        block = seed + 10*batch
        generated = await rl.collect(sampler, writer, list(range(block, block+4)), version, folder / f"draw-{batch}")
        distinct = {sample["text"]: sample for sample in generated if sample["picked"] == target}
        if distinct:
            return list(distinct.values())[:2]
    raise RuntimeError("Action-prefill sampling yielded no valid rationale")


async def sample_thinking(sampler, version, thinker, target, folder, seed, selected, existing):
    rows = await rl.collect(sampler, thinker, list(range(seed, seed+THINK_BATCH)), version, folder)
    for sample in rows:
        tokens = tuple(thinker.prefill + sample["output_ids"])
        if (sample["picked"] == target and tokens not in existing
                and audit.thinking_tokens(tokens) >= route.THINK_MIN):
            selected.append(sample)
            existing.add(tokens)
    rl.save(folder / "filter.json", dict(target=target, choices=[r["picked"] for r in rows],
        cumulative_eligible=len(selected), capped=sum(r["failure"] == "output_limit" for r in rows)))


async def publish(trainer, step, updates):
    sampler = await rl.wait(trainer.save_weights_and_get_sampling_client())
    return sampler, f"{trainer.model_id}/route-{step}/update-{updates}"


async def wait_for_first_save(trainer, previous, step):
    owned_prefix = f"tinker://{trainer.model_id}/weights/"
    if previous.startswith(owned_prefix):
        return
    rest = tinker.RestClient()
    while True:
        listed = await rl.wait(rest.list_user_checkpoints(limit=100))
        if len(listed.checkpoints) < 99:
            return
        route.status("waiting-for-checkpoint-slot", step=step, verified=step-1, checkpoint_count=len(listed.checkpoints))
        if (OUT / "STOP").exists():
            raise RuntimeError("Paused by request")
        await asyncio.sleep(20)


async def try_commit(trainer, previous, passed, updates):
    if not previous["checkpoint"].startswith(f"tinker://{trainer.model_id}/weights/"):
        listed = await rl.wait(tinker.RestClient().list_user_checkpoints(limit=100))
        if len(listed.checkpoints) >= 99:
            rl.save(OUT / "verified-awaiting-storage.json", dict(
                verified=len(passed), last_committed=len(previous["passed"]), updates=updates,
                checkpoints=len(listed.checkpoints), actions=[a["action"]["compound_id"] for a in passed],
                active_trainer=trainer.model_id))
            return previous
    saved = await route.commit(trainer, passed, updates)
    (OUT / "verified-awaiting-storage.json").unlink(missing_ok=True)
    return saved


def archived_native(step, choice, target):
    """Reuse previously filtered self-generated completions only on identical prompts."""
    found = sorted(OUT.glob(f"sessions/*/step-{step:02d}/cycle-*/accepted-thinking-examples.json"))
    for file in reversed(found):
        examples = rl.read(file)
        if len(examples) == 2 and all(e["input_ids"] == choice.ids and choice.score(
                dict(tokens=e["completion"], stop_reason="stop"))["picked"] == target for e in examples):
            return examples, str(file.relative_to(OUT))
    return [], None


def emphasize_choice(example, choice, target, answer_weight, thought_weight):
    weighted = dict(example, weights=list(example["weights"]))
    ids = example["completion"]
    offset = len(example["input_ids"])-1
    tokenizer = choice.renderer.tokenizer
    start = max(i for i, token in enumerate(ids) if token == 200004)+1

    def mark(first, count, span, weight):
        previous = 0
        for i in range(first, first+count):
            upto = len(tokenizer.decode(ids[first:i+1]))
            if upto > span[0] and previous < span[1]:
                weighted["weights"][offset+i] = max(weighted["weights"][offset+i], weight)
            if upto >= span[1]:
                break
            previous = upto

    text = tokenizer.decode(ids[start:])
    final = re.search(r'"compound_id"\s*:\s*(\d+)', text)
    assert final and int(final.group(1)) == target
    mark(start, len(ids)-start, final.span(1), answer_weight)
    if thought_weight and ids[:2] == [audit.MODEL, audit.THINK]:
        end = ids.index(audit.END, 2, start)
        thought = tokenizer.decode(ids[2:end])
        matches = list(re.finditer(r"\b(?:choose|select|pick|assay|measure|test|go with)"
                                   r"\s+(?:candidate\s+|compound\s+)?("+str(target)+r")\b", thought, re.I))
        if matches:
            mark(2, end-2, matches[-1].span(1), thought_weight)
    return weighted


def weighted_native(example, choice, target, plan):
    weighted = dict(example, weights=list(example["weights"]))
    assert weighted["completion"][:2] == [audit.MODEL, audit.THINK]
    weighted["weights"][len(weighted["input_ids"])] = plan["thinking_marker_weight"]
    return emphasize_choice(weighted, choice, target, plan["final_compound_id_weight"],
                            plan["stated_thinking_choice_weight"])


def compact_reasoning(example, choice, target, plan):
    """Preserve the sampled decision and the reasoning immediately around it."""
    ids = example["completion"]
    end = ids.index(audit.END, 2)
    tokenizer = choice.renderer.tokenizer
    mentions = [i for i in range(2, end) if tokenizer.decode([ids[i]]).strip() == str(target)]
    pivot = mentions[-1] if mentions else end
    excerpt = ids[max(2, pivot-110):min(end, pivot+75)]
    if len(excerpt) < route.THINK_MIN:
        excerpt = ids[2:end]
    compact = ids[:2] + excerpt + ids[end:]
    reconstructed = choice.score(dict(tokens=compact, stop_reason="stop"))
    assert reconstructed["picked"] == target and audit.thinking_tokens(compact) >= route.THINK_MIN
    rebuilt = route.shared.datum(choice.ids, compact)
    result = dict(example, completion=compact, weights=rebuilt.loss_fn_inputs["weights"].tolist(),
                  original_thinking_tokens=end-2, excerpt_thinking_tokens=len(excerpt))
    result = weighted_native(result, choice, target, plan)
    offset = len(choice.ids)-1
    for i, token in enumerate(excerpt, 2):
        if tokenizer.decode([token]).strip() == str(target):
            result["weights"][offset+i] = max(result["weights"][offset+i], 24.)
    return result


def replay_for_step(passed, plan, step):
    if not passed:
        return [], []
    indices = list(dict.fromkeys((len(passed)-1, (3*step) % len(passed), 0)))
    examples = []
    for i in indices:
        row = passed[i]
        choice = route.choice_for(row["observation"], plan["elites"])
        target = row["action"]["compound_id"]
        example = weighted_native(row["example"], choice, target, plan)
        examples.append(example)
        if i == len(passed)-1:
            archived, _ = archived_native(row["step"], choice, target)
            if archived:
                examples.append(weighted_native(archived[0], choice, target, plan))
    size = sum(len(e["input_ids"])+len(e["completion"]) for e in examples)
    return examples if size < 88_000 else examples[:3], indices


async def teach_step(trainer, sampler, version, obs, target, plan, passed, step, updates, folder):
    plain = route.choice_for(obs, plan["elites"])
    assert target in plain.legal and "assayed_protein" in obs["assay_context"] and not plain.prefill
    answer = for_effort(obs, plan["elites"], 0., False)
    thinker = add_prefill(route.choice_for(obs, plan["elites"]), [audit.MODEL, audit.THINK])
    last_step = step == len(plan["actions"])
    short_thinker = add_prefill(for_effort(obs, plan["elites"], 0., False), [audit.MODEL, audit.THINK]) if last_step else None
    route.status("checking-step-before-sft", step=step, verified=len(passed), updates=updates)
    replay, replayed_indices = replay_for_step(passed, plan, step)
    rl.save(folder / "replay.json", dict(assays=[passed[i]["step"] for i in replayed_indices],
        demonstration_seeds=[e["source_seed"] for e in replay]))
    seed = SEED+10000*step
    cached, cached_path = archived_native(step, plain, target)
    thought, seen = [], set()
    if last_step:
        valid_prompts = (thinker.ids, short_thinker.ids)
        for path in sorted(OUT.glob(f"sessions/*/step-{step:02d}/cycle-*/action-*/thinking*/[0-9]*.json")):
            sample = rl.read(path)
            tokens = tuple(thinker.prefill + sample["output_ids"])
            if (sample["input_ids"] in valid_prompts and sample["picked"] == target and tokens not in seen
                    and audit.thinking_tokens(tokens) >= route.THINK_MIN):
                thought.append(sample)
                seen.add(tokens)
    for cycle in range(MAX_CYCLES):
        stage = folder / f"cycle-{cycle+1}"
        phase_seed = seed + 1000*cycle
        route.status("writing-rationales-with-action-prefilled", step=step, verified=len(passed), cycle=cycle+1)
        demonstrated = await write_answers(sampler, version, obs, target, plan, stage / "answer-writer", phase_seed)
        native = cached if cycle == 0 else []
        for attempt in range(MAX_ACTION_UPDATES):
            route.status("action-and-rationale-sft", step=step, verified=len(passed), cycle=cycle+1,
                         attempt=attempt+1, updates=updates)
            examples = [answer_example(answer, r, emphasis=1 if attempt < 2 else 8) for r in demonstrated]
            if last_step:
                examples.extend(answer_example(plain, r, emphasis=16) for r in demonstrated[:1])
            block = stage / f"action-{attempt+1:02d}"
            lr = (2e-4 if attempt < 3 else 3e-4) if last_step else (LR if attempt < 3 else 2e-4)
            await route.optimize(trainer, examples + replay, block, lr)
            updates += 1
            if native:
                rl.save(block / "reused-trace-source.json", dict(source=cached_path))
                break
            sampler, version = await publish(trainer, step, updates)
            route.status("collecting-correct-thinking-traces", step=step, verified=len(passed), cycle=cycle+1,
                         attempt=attempt+1, have=len(thought), need=2, updates=updates)
            if short_thinker is not None and len(thought) < 2:
                await sample_thinking(sampler, version, short_thinker, target, block / "thinking-zero-effort",
                                      phase_seed+500+THINK_BATCH*attempt, thought, seen)
            if len(thought) < 2:
                await sample_thinking(sampler, version, thinker, target, block / "thinking",
                                      phase_seed+100+THINK_BATCH*attempt, thought, seen)
            if len(thought) >= 2:
                break
        if not native:
            if len(thought) < 2:
                continue
            native = [route.training_example(plain, r, thinker) for r in thought[:2]]
        native = [compact_reasoning(example, plain, target, plan) if last_step
                  else weighted_native(example, plain, target, plan) for example in native]
        rl.save(stage / "accepted-thinking-examples.json", native)
        for i, example in enumerate(native, 1):
            route.status("thinking-trace-sft", step=step, verified=len(passed), cycle=cycle+1, trace=i, updates=updates)
            await route.optimize(trainer, [example, *replay], stage / f"thinking-fit-{i:02d}",
                                 2e-4 if last_step else LR)
            updates += 1
        for repair in range(plan["thinking_repair_updates"]+1):
            if repair:
                route.status("reinforcing-thinking-without-answer-only-sft", step=step, verified=len(passed),
                             cycle=cycle+1, repair=repair, updates=updates)
                await route.optimize(trainer, native + replay, stage / f"thinking-repair-{repair:02d}",
                                     2e-4 if last_step else LR)
                updates += 1
            sampler, version = await publish(trainer, step, updates)
            route.status("checking-unprefilled-thinking-and-choice", step=step, verified=len(passed), cycle=cycle+1,
                         repair=repair, updates=updates)
            check = stage / ("after" if repair == 0 else f"after-repair-{repair:02d}")
            good = await route.verify(sampler, version, plain, check, target, step, 10*cycle+repair+1, passed, plan)
            if good:
                selected = good[0]
                result = dict(step=step, source_seed=selected["seed"], action=rl.parse(selected["text"]),
                              observation=obs, example=weighted_native(
                                  route.training_example(plain, selected, plain), plain, target, plan),
                              attempts=cycle+1)
                return result, sampler, version, updates
    raise RuntimeError(f"Step {step} still failed the unprefilled gate after {MAX_CYCLES} two-stage cycles")


def replay_state(row, graph, passed, plan):
    ep = rl.Episode(row, graph)
    for item in passed:
        assert route.observation(ep) == item["observation"]
        assert item["action"]["compound_id"] in plan["actions"]
        ep.step(item["action"])
    return ep


async def choose_verified_move(sampler, version, ep, plan, step, folder):
    obs = route.observation(ep)
    plain = route.choice_for(obs, plan["elites"])
    allowed = [cid for cid in plan["actions"] if cid in plain.legal]
    assert allowed, "Verified 22-assay subgraph must remain reachable"
    seed = SEED+600000+step*10
    rows = await rl.collect(sampler, plain, list(range(seed, seed+route.PROBES)), version, folder / "before")
    strength = Counter(r["picked"] for r in rows if r["picked"] in allowed and route.qualifies(r, r["picked"]))
    target = max(allowed, key=lambda cid: strength[cid])
    rl.save(folder / "chosen-move.json", dict(eligible_optimal_moves=allowed, target=target,
        before_choices=[r["picked"] for r in rows], reasoning_and_target_probes=strength[target],
        invariant="A legal move in this fixed 22-assay set preserves the verified 22-assay recovery."))
    return obs, target


async def run(row, graph, plan):
    started = time.monotonic()
    await rl.requirement_checks(0, check_training=True)
    state = await route.recover(plan)
    service = tinker.ServiceClient(display_name="RORgamma route action SFT then independent thinking")
    success = False
    try:
        route.status("restoring-checkpoint", verified=len(state["passed"]), updates=state["updates"])
        trainer = await rl.trainer_for(service, state["checkpoint"])
        info = trainer.get_info().model_dump(mode="json")
        assert info["model_data"]["model_name"] == rl.FREE_MODEL and info["lora_rank"] == sft.RANK
        session = OUT / "sessions" / trainer.model_id.replace(":", "-")
        rl.save(session / "provider.json", info)
        passed = list(state["passed"])
        updates = state["updates"]
        sampler, version = await publish(trainer, len(passed), updates)
        assert not passed or (OUT / "from-start-baseline.json").exists()
        baseline = await from_start(sampler, plan["start_checkpoint"] + "#ephemeral-baseline", row, graph, plan)
        ep = replay_state(row, graph, passed, plan)
        for step in range(len(passed)+1, len(plan["actions"])+1):
            if (OUT / "STOP").exists():
                raise RuntimeError("Paused by request")
            folder = session / f"step-{step:02d}"
            route.status("checking-legal-optimal-next-assays", step=step, verified=len(passed), updates=updates)
            obs, target = await choose_verified_move(sampler, version, ep, plan, step, folder)
            result, sampler, version, updates = await teach_step(
                trainer, sampler, version, obs, target, plan, passed, step, updates, folder)
            passed.append(result)
            ep.step(result["action"])
            state = await try_commit(trainer, state, passed, updates)
        assert ep.score()["elite_recovered"] == 16
        if len(state["passed"]) < len(passed):
            await wait_for_first_save(trainer, state["checkpoint"], len(passed))
            state = await try_commit(trainer, state, passed, updates)
        assert len(state["passed"]) == len(passed)
        ordered_actions = [item["action"]["compound_id"] for item in passed]
        assert set(ordered_actions) == set(plan["actions"])
        final_plan = dict(plan, actions=ordered_actions)
        route.status("evaluating-free-rollouts", verified=len(passed), updates=updates, rollouts=2)
        evaluation = await route.rollout(sampler, version, row, graph, [SEED+901000, SEED+902000],
                                         session.relative_to(OUT) / "final-rollouts", final_plan)
        rl.save(OUT / "report.json", dict(plan=plan, initial_route_check=baseline,
            final_state=state["checkpoint"], updates=updates, verified_steps=len(passed),
            trained_route=ordered_actions, routed_score=ep.score(), free_rollouts=evaluation,
            seconds=time.monotonic()-started))
        route.status("complete", verified=len(passed), updates=updates)
        success = True
    finally:
        try:
            await asyncio.wait_for(service.close("success" if success else "errored"), 30)
        except (TimeoutError, tinker.APIError) as error:
            rl.save(OUT / "session-close.json", dict(error=str(error)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    with (OUT / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (OUT / "report.json").exists():
            return
        row, graph, plan = setup()
        path = OUT / "preflight-final-excerpt.json"
        if args.run:
            if rl.read(path) != plan:
                raise RuntimeError("Offline preflight no longer matches")
            try:
                asyncio.run(run(row, graph, plan))
            except Exception as error:
                route.status("interrupted", reason=str(error), error_type=type(error).__name__)
                raise
        else:
            ep = rl.Episode(row, graph)
            obs, target = route.observation(ep), plan["actions"][0]
            writer = action_writer(obs, target, plan)
            check = "Test this listed analog."
            suffix = writer.renderer.tokenizer.encode_ordinary(check + '"}')+[audit.END, audit.STOP]
            sample = writer.score(dict(stop_reason="stop", tokens=suffix))
            assert sample["picked"] == target
            assert rl.parse(sample["text"])["rationale"] == check
            answer = for_effort(obs, plan["elites"], 0., False)
            sample["seed"] = 0
            answer_example(answer, sample, emphasis=8)
            plain = route.choice_for(obs, plan["elites"])
            thinker = add_prefill(route.choice_for(obs, plan["elites"]), [audit.MODEL, audit.THINK])
            assert thinker.ids == plain.ids+[audit.MODEL, audit.THINK]
            assert plain.renderer.tokenizer.decode(plain.ids).count("Thinking effort level: 0.05") == 1
            assert answer.renderer.tokenizer.decode(answer.ids).count("Thinking effort level: 0") == 1
            manifest = OUT / "manifest.json"
            if manifest.exists():
                state = rl.read(manifest)
                restored = replay_state(row, graph, state["passed"], plan)
                restored_choice = route.choice_for(route.observation(restored), plan["elites"])
                scheduled = next(c for c in plan["actions"] if c in restored_choice.legal)
                examples, _ = archived_native(len(state["passed"])+1, restored_choice, scheduled)
                for example in examples:
                    weighted = weighted_native(example, restored_choice, scheduled, plan)
                    assert weighted["weights"][len(restored_choice.ids)] == plan["thinking_marker_weight"]
                    if len(state["passed"])+1 == len(plan["actions"]):
                        compact_reasoning(example, restored_choice, scheduled, plan)
            rl.save(path, plan)
            print("Checked all 22 assay transitions and both stages' exact token rendering.")


if __name__ == "__main__":
    main()
