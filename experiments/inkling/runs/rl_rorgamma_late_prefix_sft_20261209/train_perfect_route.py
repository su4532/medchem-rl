"""Teach the verified RORγ route in order, with an unprefilled thinking gate."""
import argparse
import asyncio
from copy import deepcopy
import fcntl
import math
import re
import time

import restore_thinking as shared

rl, sft, tinker, audit = shared.rl, shared.sft, shared.tinker, shared.audit
OUT = sft.OUT / "perfect-route"
ROUTE = sft.ROOT.parent / "output/rorgamma-minimum-assay-route-20261209/route.json"
PARENT = rl.PARENT
EFFORT, CAP = .05, 8192
SEED = 829200000
PROBES = 3
DEMO_COUNT = 2
MAX_UPDATES = 6
THINK_MIN = 32
CHECKPOINT_NAME = "ror-gamma-verified-route"
LABEL_LEAK = re.compile(
    r"(?:was told|have been told|user (?:already )?(?:gave|specified|instructed|told)|"
    r"already (?:made|assigned|specified|given|decided)|for this demonstration|"
    r"teacher (?:says|picked|selected)|gold answer|oracle(?:'s)? (?:pick|choice))", re.I
)
PROMPT_META = re.compile(r"\b(?:user|instructed|assigned|prompt|JSON|markdown|format|rationale|one sentence|word count)\b", re.I)


def status(phase, **fields):
    rl.save(OUT / "progress.json", dict(phase=phase, updated_at=time.time(), **fields))


def read_inputs():
    rl.C["max_new_tokens"] = sft.C["max_new_tokens"] = CAP
    row_path, graph_path = PARENT / "private/row.json", PARENT / "private/environment.json"
    row, graph = rl.read(row_path), rl.read(graph_path)
    expected = rl.read(ROUTE)
    assert expected["graph_sha256"] == rl.digest(graph_path)
    assert expected["start"] == row["start_id"] and row["additional_budget"] == 28
    start = rl.read(shared.OUT / "report.json")
    assert start["smallest_passing_dose"] == 2 and start["doses"][-1]["qualified"] == 64
    ep = rl.Episode(row, graph)
    exact = {ep.to_id[key]: n["measurement"]["p_activity"] for key, n in ep.nodes.items()
             if n["measurement"].get("relation", "=") == "=" and n["measurement"]["p_activity"] is not None}
    elite = sorted(key for key, value in exact.items() if value >= max(exact.values()) - math.log10(3) - 1e-10)
    actions = []
    for node in expected["legal_single_hop_assays"]:
        assert node in ep.frontier()
        cid = ep.to_id[node]
        actions.append(cid)
        ep.step(dict(action="assay", compound_id=cid, rationale="Test this listed analog."))
    assert len(actions) == expected["new_assays"] == 22 and ep.score()["elite_recovered"] == len(elite) == 16
    plan = dict(start_checkpoint=start["final_state"], route_sha256=rl.digest(ROUTE), graph_sha256=rl.digest(graph_path),
                row_sha256=rl.digest(row_path), code_sha256=rl.digest(__file__), actions=actions, elites=elite,
                assay_budget=28, effort=EFFORT, cap=CAP, probes_per_step=PROBES, minimum_thinking_tokens=THINK_MIN,
                trace_examples_per_step=DEMO_COUNT, max_updates_per_step=MAX_UPDATES, seed_base=SEED,
                learning_rate=2e-4, visible_answer_loss_weight=8., thinking_decision_weight=20.,
                thinking_supervision="decision first, followed by teacher chemistry with prompt references removed")
    return row, graph, plan


def observation(ep):
    obs = ep.observation()
    obs["response_token_limit"] = CAP
    return obs


def choice_for(obs, elite, target=None):
    choice = sft.Choice(dict(observation=obs, eligible_elites=elite), EFFORT, False, teacher=target)
    if target is not None:
        choice.prefill = [audit.MODEL, audit.THINK]
        choice.ids = choice.ids + choice.prefill
        choice.prompt = tinker.ModelInput.from_ints(choice.ids)
    return choice


def qualifies(row, target):
    return (row["picked"] == target and row["output_ids"][:2] == [audit.MODEL, audit.THINK]
            and audit.thinking_tokens(row["output_ids"]) >= THINK_MIN)


def training_example(choice, row, prefixed):
    continuation = prefixed.prefill + row["output_ids"]
    datum = shared.datum(choice.ids, continuation)
    location = max(i for i, token in enumerate(continuation) if token == 200004)
    weights = datum.loss_fn_inputs["weights"].tolist()
    start = len(choice.ids) - 1 + location + 1
    weights[start:] = [2.] * (len(weights) - start)
    return dict(input_ids=choice.ids, completion=continuation, weights=weights, source_seed=row["seed"])


def grounded_example(choice, sample, teacher, target):
    example = training_example(choice, sample, teacher)
    original = example["completion"]
    text_start = max(i for i, token in enumerate(original) if token == 200004)
    thinking_end = original.index(audit.END, 2, text_start)
    thought = teacher.renderer.tokenizer.decode(original[2:thinking_end])
    parts = re.split(r"(?<=[.!?])\s+|\n+", thought)
    chemistry = " ".join(s.strip() for s in parts if s.strip() and not PROMPT_META.search(s)
                         and not LABEL_LEAK.search(s))
    action = rl.parse(sample["text"])
    tokenizer = choice.renderer.tokenizer
    decision = tokenizer.encode_ordinary(f"I will assay compound {target} next. ")
    evidence = tokenizer.encode_ordinary(chemistry or action["rationale"])
    if len(decision) + len(evidence) < THINK_MIN:
        evidence += tokenizer.encode_ordinary(
            " Compare the candidate with the measured structural neighbors and use the assay to resolve its activity.")
    output = [audit.MODEL, audit.THINK] + decision + evidence[:240] + original[thinking_end:]
    assert choice.score(dict(tokens=output, stop_reason="stop"))["picked"] == target
    assert audit.thinking_tokens(output) >= THINK_MIN
    datum = shared.datum(choice.ids, output)
    weights = datum.loss_fn_inputs["weights"].tolist()
    first = len(choice.ids)-1
    weights[first+2:first+2+len(decision)] = [20.] * len(decision)
    final = first + max(i for i, token in enumerate(output) if token == 200004)+1
    weights[final:] = [8.] * (len(weights)-final)
    return dict(input_ids=choice.ids, completion=output, weights=weights,
                source_seed=sample["seed"], teacher_normalized=True)


async def demonstrations(sampler, version, choice, obs, target, plan, folder, step, attempt):
    teacher = choice_for(obs, plan["elites"], target=target)
    example_file = folder / "examples.json"
    if example_file.exists():
        return rl.read(example_file)
    examples, seen = [], set()
    for part in range(3):
        batch_seed = SEED + 300000 + 1000*step + 100*attempt + 8*part
        rows = await rl.collect(sampler, teacher, list(range(batch_seed, batch_seed+6)), version,
                                folder / f"teacher-{part+1}")
        for row in rows:
            thought = " ".join(m.get("reasoning_content", "") for m in row.get("parsed_messages", []))
            tokens = tuple(row["output_ids"])
            if (row["picked"] == target and tokens not in seen and thought
                    and audit.thinking_tokens(teacher.prefill + row["output_ids"]) >= THINK_MIN):
                examples.append(grounded_example(choice, row, teacher, target))
                seen.add(tokens)
        if len(examples) >= DEMO_COUNT:
            selected = examples[:DEMO_COUNT]
            rl.save(example_file, selected)
            return selected
    raise RuntimeError(f"Step {step} teacher produced only {len(examples)} qualifying traces")


async def optimize(trainer, examples, folder, lr):
    datums = []
    for e in examples:
        ids = e["input_ids"] + e["completion"]
        datums.append(tinker.Datum(model_input=tinker.ModelInput.from_ints(ids[:-1]),
            loss_fn_inputs={"target_tokens": ids[1:], "weights": e["weights"]}))
    started = time.monotonic()
    result = await rl.wait(trainer.forward_backward(datums, loss_fn="cross_entropy"))
    loss = result.metrics["loss:sum"]
    if not math.isfinite(loss):
        raise RuntimeError("Nonfinite SFT loss")
    optim = await rl.wait(trainer.optim_step(tinker.AdamParams(
        learning_rate=lr, beta1=sft.C["adam_beta1"], beta2=sft.C["adam_beta2"],
        eps=sft.C["adam_eps"], weight_decay=sft.C["weight_decay"], grad_clip_norm=sft.C["grad_clip_norm"])))
    norm = optim.metrics["unclipped_grad_l2:mean"]
    if not math.isfinite(norm) or norm <= 0:
        raise RuntimeError("Invalid SFT gradient")
    record = dict(loss=loss, gradient_norm=norm, seconds=time.monotonic()-started,
                  demonstration_seeds=[e["source_seed"] for e in examples], learning_rate=lr)
    rl.save(folder / "optimizer.json", record)


def replay_passed(row, graph, passed, plan):
    ep = rl.Episode(row, graph)
    for item, target in zip(passed, plan["actions"]):
        assert observation(ep) == item["observation"] and item["action"]["compound_id"] == target
        ep.step(item["action"])
    return ep


async def recover(plan):
    path = OUT / "manifest.json"
    state = rl.read(path) if path.exists() else dict(checkpoint=plan["start_checkpoint"], passed=[], updates=0)
    entry = OUT / "checkpoint-journal.json"
    if not entry.exists():
        return state
    pending = rl.read(entry)
    if len(pending["passed"]) <= len(state["passed"]):
        return state
    run_id = pending["run_id"]
    listed = await rl.wait(tinker.RestClient().list_checkpoints(run_id))
    for ckpt in listed.checkpoints:
        if ckpt.tinker_path == pending["checkpoint"] and ckpt.user_metadata == pending["metadata"]:
            recovered = {k: pending[k] for k in ("checkpoint", "passed", "updates")}
            rl.save(path, recovered)
            return recovered
    return state


async def commit(trainer, passed, updates):
    step = len(passed)
    checkpoint = f"tinker://{trainer.model_id}/weights/{CHECKPOINT_NAME}"
    metadata = dict(route_step=str(step), status="verified")
    state = dict(checkpoint=checkpoint, passed=passed, updates=updates)
    rl.save(OUT / "checkpoint-journal.json", dict(**state, metadata=metadata, run_id=trainer.model_id))
    status("saving-verified-state", verified=step, updates=updates)
    ckpt = await rl.wait(trainer.save_state(CHECKPOINT_NAME, overwrite=True, ttl_seconds=rl.TTL, user_metadata=metadata))
    assert ckpt.path == checkpoint
    rl.save(OUT / "manifest.json", state)
    return state


def replay_examples(passed, step):
    if not passed:
        return []
    picks = list(dict.fromkeys((len(passed)-1, (3*step) % len(passed), 0)))
    return [passed[i]["example"] for i in picks]


async def verify(sampler, version, choice, folder, target, step, attempt, passed, plan):
    start = SEED + 1000*step + 20*attempt
    probes = rl.collect(sampler, choice, list(range(start, start+PROBES)), version, folder / "current")
    if passed and attempt:
        previous = passed[0] if step % 2 == 0 else passed[-1]
        earlier = choice_for(previous["observation"], plan["elites"])
        old = rl.collect(sampler, earlier, [start+PROBES], version, folder / "retention")
        rows, old_rows = await asyncio.gather(probes, old)
        retained = qualifies(old_rows[0], previous["action"]["compound_id"])
    else:
        rows = await probes
        retained = True
    good = [row for row in rows if qualifies(row, target)]
    rl.save(folder / "gate.json", dict(step=step, target=target, expected_probes=PROBES, passing=len(good),
        thought=sum(audit.thinking_tokens(row["output_ids"]) >= THINK_MIN for row in rows),
        valid=sum(row["picked"] is not None for row in rows), retention=retained,
        choices=[row["picked"] for row in rows]))
    return good if len(good) == PROBES and retained else []


async def rollout(sampler, version, row, graph, seeds, name, plan):
    async def one(seed):
        ep = rl.Episode(row, graph)
        output = []
        while not ep.terminal:
            index = len(output)
            choice = choice_for(observation(ep), plan["elites"])
            folder = OUT / name / f"seed-{seed}" / f"step-{index+1:02d}"
            decision, = await rl.collect(sampler, choice, [seed + index], version, folder)
            output.append(dict(compound=decision["picked"], reasoning_tokens=audit.thinking_tokens(decision["output_ids"]),
                               failure=decision["failure"]))
            if decision["picked"] is None:
                break
            ep.step(rl.parse(decision["text"]))
        route_prefix = 0
        for action, expected in zip(output, plan["actions"]):
            if action["compound"] != expected:
                break
            route_prefix += 1
        summary = dict(seed=seed, route_prefix=route_prefix, valid_assays=len(ep.measured)-1, decisions=output,
                       thinking_turns=sum(x["reasoning_tokens"] >= THINK_MIN for x in output), score=ep.score())
        rl.save(OUT / name / f"seed-{seed}" / "summary.json", summary)
        return summary
    divided = await asyncio.gather(*(one(seed) for seed in seeds))
    return divided


async def work(row, graph, plan):
    started = time.monotonic()
    await rl.requirement_checks(1, check_training=True)
    state = await recover(plan)
    service = tinker.ServiceClient(display_name="RORgamma perfect route sequential thinking SFT")
    success = False
    try:
        status("restoring-verified-state", verified=len(state["passed"]))
        trainer = await rl.trainer_for(service, state["checkpoint"])
        info = trainer.get_info().model_dump(mode="json")
        assert info["model_data"]["model_name"] == rl.FREE_MODEL and info["lora_rank"] == sft.RANK
        session = OUT / "sessions" / trainer.model_id.replace(":", "-")
        rl.save(session / "provider.json", info)
        sampler = await rl.wait(trainer.save_weights_and_get_sampling_client())
        version = state["checkpoint"] + f"/snapshot-after-{len(state['passed'])}"
        ep = replay_passed(row, graph, state["passed"], plan)
        updates = state["updates"]
        passed = list(state["passed"])
        for step, target in enumerate(plan["actions"][len(passed):], len(passed)+1):
            if (OUT / "STOP").exists():
                raise RuntimeError("Paused by request")
            folder = session / f"step-{step:02d}"
            obs = observation(ep)
            choice = choice_for(obs, plan["elites"])
            assert target in choice.legal and "assayed_protein" in obs["assay_context"]
            for attempt in range(MAX_UPDATES+1):
                block = folder / f"check-{attempt:02d}"
                status("checking-step-without-prefill", step=step, verified=len(passed), attempt=attempt, updates=updates)
                good = await verify(sampler, version, choice, block, target, step, attempt, passed, plan)
                if good:
                    picked = good[0]
                    action = rl.parse(picked["text"])
                    passed.append(dict(step=step, source_seed=picked["seed"], action=action, observation=obs,
                                       example=training_example(choice, picked, choice), attempts=attempt))
                    ep.step(action)
                    state = await commit(trainer, passed, updates)
                    break
                if attempt == MAX_UPDATES:
                    raise RuntimeError(f"Step {step} failed its unprefilled gate after {MAX_UPDATES} updates")
                block = folder / f"fit-{attempt+1:02d}"
                status("generating-matched-demonstrations", step=step, verified=len(passed), attempt=attempt+1)
                examples = await demonstrations(sampler, version, choice, obs, target, plan, block, step, attempt)
                status("training-step", step=step, verified=len(passed), attempt=attempt+1, updates=updates)
                await optimize(trainer, examples + replay_examples(passed, step), block, plan["learning_rate"])
                updates += 1
                sampler = await rl.wait(trainer.save_weights_and_get_sampling_client())
                version = f"{trainer.model_id}/step-{step}/update-{updates}"
        assert ep.score()["elite_recovered"] == ep.score()["elite_count"] == 16
        rl.save(OUT / "verified-route.json", dict(state=state["checkpoint"], trained_steps=len(passed),
            updates=updates, forced_history_score=ep.score(), pass_attempts=[p["attempts"] for p in passed]))
        status("evaluating-free-rollouts", verified=len(passed), updates=updates, rollouts=2)
        final = await rollout(sampler, version, row, graph, [SEED+510000, SEED+520000],
                              session.relative_to(OUT) / "final-rollouts", plan)
        rl.save(OUT / "report.json", dict(plan=plan, final_state=state["checkpoint"], trained_steps=len(passed),
            updates=updates, routed_score=ep.score(), free_rollouts=final, seconds=time.monotonic()-started))
        status("complete", verified=len(passed), updates=updates)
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
        row, graph, plan = read_inputs()
        path = OUT / "preflight-grounded.json"
        if args.run:
            if rl.read(path) != plan:
                raise RuntimeError("Offline preflight changed before launch")
            try:
                asyncio.run(work(row, graph, plan))
            except Exception as error:
                status("interrupted", reason=str(error), error_type=type(error).__name__)
                raise
        else:
            ep = rl.Episode(row, graph)
            obs = observation(ep)
            obs_copy = deepcopy(obs)
            choice = choice_for(obs, plan["elites"])
            assert obs_copy == obs and plan["actions"][0] in choice.legal
            rendered = choice.renderer.tokenizer.decode(choice.ids)
            assert rendered.count("Thinking effort level: 0.05") == 1
            assert choice.ids[-2:] != [audit.MODEL, audit.THINK]
            rl.save(path, plan)
            print("Verified all 22 single-hop assay decisions, all 16 elites, and the unprefilled prompt.")


if __name__ == "__main__":
    main()
