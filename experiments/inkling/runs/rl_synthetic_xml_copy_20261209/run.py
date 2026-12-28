"""Adapt Berkeley's format_copy check to the existing native Tinker PPO path."""
import argparse
import asyncio
import fcntl
import importlib.util
import math
from pathlib import Path
import random
from statistics import mean
import time

from answer_parsing import extract_number_from_xml_answer, extract_xml_answer_content, is_strict_xml_answer
from tml_renderers import chat, renderers
from tml_renderers.tinker import token_spans_to_tinker_model_input


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
COIN = ROOT.parent / "rl_synthetic_coin_positive_control_balanced_20261208"
spec = importlib.util.spec_from_file_location("coin_controls", COIN / "run.py")
coin = importlib.util.module_from_spec(spec)
spec.loader.exec_module(coin)
import native

tinker = coin.tinker
CONFIG = dict(coin.C, display_name="Berkeley XML copy positive control", learning_rate=1e-5, max_new_tokens=24)
UPDATES, GROUPS, GROUP = 12, 4, 8
EVAL = 64
SYSTEMS = {
    "berkeley": "You are a strict formatter.\nReturn the final answer as XML using exactly one tag: <answer>...</answer>.\nOutput only the XML tag and nothing else.",
    "plain_or_answer": "Copy the supplied integer exactly. Either the plain number or the number inside <answer>...</answer> is an acceptable reply.",
    "answer_or_plain": "Copy the supplied integer exactly. You may wrap your answer in <answer>...</answer> or write only the plain number.",
    "value_or_answer": "Copy the supplied integer exactly. Choose either <value>...</value> or <answer>...</answer> and put the number inside it. Use only one pair of tags.",
    "answer_or_value": "Copy the supplied integer exactly. Choose either <answer>...</answer> or <value>...</value> and put the number inside it. Use only one pair of tags.",
}
TARGETS = random.Random(1532901).sample(range(-5000, 5001), EVAL + 6 + UPDATES * GROUPS * 2)
HELD_OUT, SCREEN, TRAIN = TARGETS[:EVAL], TARGETS[EVAL:EVAL+6], TARGETS[EVAL+6:]
RENDERER = renderers.Inkling2(effort=CONFIG["effort"])
MESSAGE_END, SAMPLING_END = 200010, 200006


def status(phase, **details):
    coin.save(OUT / "progress.json", dict(phase=phase, at=time.time(), **details))


def input_ids(mode, target):
    messages = [{"role": "system", "content": SYSTEMS[mode]},
                {"role": "user", "content": f"Copy this integer exactly: {target}"}]
    examples = []
    for answer in ("A", "B"):
        conversation = chat.MessageList.from_openai_chat_dicts([*messages, {"role": "assistant", "content": answer}])
        sample, = RENDERER.render_for_sft(conversation)
        examples.append(token_spans_to_tinker_model_input(sample.input_token_spans).to_ints())
    position, = [i for i, (a, b) in enumerate(zip(*examples, strict=True)) if a != b]
    prefix = examples[0][:position]
    decoded = RENDERER.tokenizer.decode(prefix)
    assert decoded.endswith("<|message_model|><|content_text|>")
    assert all(item["content"] in decoded for item in messages)
    return prefix


def score(text, number):
    parsed = extract_number_from_xml_answer(text)
    exact = parsed is not None and abs(parsed - number) < 1e-6
    has_xml = extract_xml_answer_content(text) is not None
    strict = is_strict_xml_answer(text)
    reward = .2 * has_xml + .1 * strict + exact
    return dict(reward=reward, exact=exact, has_xml=has_xml, strict=strict, clean_copy=exact and strict)


def visible_answer(ids):
    end = len(ids)
    if end and ids[end - 1] == SAMPLING_END:
        end -= 1
    if end and ids[end - 1] == MESSAGE_END:
        end -= 1
    return RENDERER.tokenizer.decode(ids[:end])


def summarize(rows):
    return dict(samples=len(rows), **{name: mean(r[name] for r in rows) for name in
                                    ("reward", "exact", "has_xml", "strict", "clean_copy")})


async def collect(sampler, mode, jobs, version, folder, meter):
    folder.mkdir(parents=True, exist_ok=True)
    prompts = {number: input_ids(mode, number) for number, _ in jobs}
    limit = asyncio.Semaphore(12)

    async def one(number, seed):
        p = folder / f"{seed}.json"
        ids = prompts[number]
        if p.exists():
            row = coin.read(p)
            expected = score(row["text"], number)
            if (row["number"] != number or row["seed"] != seed or row["input_ids"] != ids
                    or row["behavior_version"] != version or any(row[k] != v for k, v in expected.items())):
                raise RuntimeError("Saved sample no longer matches its evaluator or policy")
            return row
        settings = tinker.SamplingParams(max_tokens=24, temperature=1., top_p=1., top_k=-1,
                                         seed=seed, stop=RENDERER.stop())
        async with limit:
            response = await meter.wait(sampler.sample(
                prompt=tinker.ModelInput.from_ints(ids), num_samples=1, sampling_params=settings,
            ))
        raw = coin.sample_json(response)
        sequence, = raw["sequences"]
        generated, logps = sequence["tokens"], sequence["logprobs"]
        if len(generated) != len(logps) or any(not math.isfinite(v) for v in logps):
            raise RuntimeError("Missing behavior likelihoods")
        text = visible_answer(generated)
        row = dict(**score(text, number), text=text, raw=raw, number=number, seed=seed, input_ids=ids,
                   output_ids=generated, sampling_logps=logps, behavior_version=version,
                   assay_index=0, turn=0, sampling_params=settings.model_dump(mode="json"))
        coin.save(p, row)
        return row

    return await asyncio.gather(*(one(number, seed) for number, seed in jobs))


async def verify_capacity(meter, extra):
    caps = await meter.wait(tinker.RestClient().get_server_capabilities())
    if coin.FREE_MODEL not in str(caps):
        raise RuntimeError("Requested free route is unavailable")
    usage = await meter.wait(tinker.AdminClient().get_current_checkpoint_storage_usage())
    if (usage.effective_rate_usd_per_gigabyte_month != 0
            or sum(x.checkpoint_count for x in usage.data) + extra >= 100
            or sum(x.size_bytes for x in usage.data) >= 95_000_000_000):
        raise RuntimeError("Insufficient free checkpoint storage")


async def choose_prompt(sampler, version, meter):
    selected = OUT / "selection.json"
    if selected.exists():
        return coin.read(selected)["mode"]
    modes = {}
    for mode in SYSTEMS:
        status("screening-prompt", mode=mode)
        jobs = [(number, 862100000 + i * GROUP + j) for i, number in enumerate(SCREEN) for j in range(GROUP)]
        rows = await collect(sampler, mode, jobs, version, OUT / "screen" / mode, meter)
        summary = summarize(rows)
        summary["mixed_groups"] = sum(
            len({r["reward"] for r in rows[i * GROUP:(i + 1) * GROUP]}) > 1 for i in range(len(SCREEN))
        )
        modes[mode] = summary
        coin.save(OUT / "screen-summary.json", modes)
        if mode == "berkeley" and .10 <= summary["clean_copy"] <= .85 and summary["mixed_groups"] >= 2:
            break
    else:
        eligible = [mode for mode in modes if .06 <= modes[mode]["clean_copy"] <= .90 and modes[mode]["mixed_groups"] >= 2]
        if not eligible:
            raise RuntimeError("The prompt screen found no XML task with enough mixed rewards")
        mode = max(eligible, key=lambda v: (modes[v]["mixed_groups"], -abs(modes[v]["clean_copy"] - .5)))
    coin.save(selected, dict(mode=mode, system=SYSTEMS[mode], screen=modes))
    return mode


def group_credit(groups):
    episodes, advantages, audits = [], [], []
    mixed = [rows for rows in groups if len({row["reward"] for row in rows}) > 1]
    for rows in mixed:
        lanes = [[row] if row["output_ids"] else [] for row in rows]
        outcomes = [{"environment_id": "xml-copy", "immediate_rewards": [r["reward"]]} for r in rows]
        values, audit = coin.turn_advantages(outcomes, lanes, assignment="terminal")
        episodes.extend(lanes)
        advantages.extend([value / len(mixed) for value in lane] for lane in values)
        audits.append(audit)
    return episodes, advantages, audits


def validate_sources():
    for name, entry in coin.read(ROOT / "reward-provenance.json").items():
        if coin.digest(ROOT / name) != entry["sha256"]:
            raise RuntimeError(f"Berkeley source drift in {name}")
    for root in (coin.REFERENCE, COIN):
        for name, digest in coin.read(root / "frozen-hashes.json").items():
            if coin.digest(root / name) != digest:
                raise RuntimeError(f"Frozen dependency drift in {name}")


async def run():
    with (OUT / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (OUT / "report.json").exists():
            return
        validate_sources()
        initial = coin.read(coin.REFERENCE / "private/shared-initial.json")
        backend = coin.NativeBackend(CONFIG, coin.Meter(OUT / "usage.json", 1))
        meter = backend.meter
        await verify_capacity(meter, 5)
        await coin.require_training_slot()
        backend.service = tinker.ServiceClient(display_name=CONFIG["display_name"])
        success = False
        try:
            baseline_sampler = await meter.wait(backend.service.create_sampling_client(model_path=initial["sampler"]))
            mode = await choose_prompt(baseline_sampler, initial["sampler"], meter)
            plan = dict(mode=mode, system=SYSTEMS[mode], held_out=HELD_OUT, training=TRAIN,
                        updates=UPDATES, groups=GROUPS, per_group=GROUP, loss_divisor=CONFIG["loss_divisor"],
                        learning_rate=CONFIG["learning_rate"], source=coin.digest(Path(__file__)))
            if (OUT / "plan.json").exists() and coin.read(OUT / "plan.json") != plan:
                raise RuntimeError("Frozen XML plan changed")
            coin.save(OUT / "plan.json", plan)
            jobs = [(number, 862300000 + i) for i, number in enumerate(HELD_OUT)]
            status("baseline-evaluation", mode=mode)
            before = await collect(baseline_sampler, mode, jobs, initial["sampler"], OUT / "baseline", meter)
            coin.save(OUT / "baseline-summary.json", summarize(before))
            resume_path = OUT / "resume.json"
            resume = coin.read(resume_path) if resume_path.exists() else dict(
                weights=initial["state"], step=0, trajectory=[],
            )
            status("restoring-trainer", completed=resume["step"])
            trainer = await meter.wait(backend.service.create_training_client_from_state_with_optimizer(resume["weights"]))
            info = trainer.get_info().model_dump(mode="json")
            if info["model_data"]["model_name"] != coin.FREE_MODEL or info["lora_rank"] != CONFIG["rank"]:
                raise RuntimeError("Unexpected training model")
            attempt = OUT / "training" / trainer.model_id.replace(":", "-")
            coin.save(attempt / "model.json", info)
            history = resume["trajectory"]
            sampler = baseline_sampler if resume["step"] == 0 else await meter.wait(
                trainer.save_weights_and_get_sampling_client()
            )
            version = initial["sampler"] if resume["step"] == 0 else f"{trainer.model_id}/snapshot-step-{resume['step']}"
            for step in range(resume["step"] + 1, UPDATES + 1):
                folder = attempt / f"step-{step:02d}"
                hits = []
                for retry in range(2):
                    status("rollouts", step=step, batch=retry + 1)
                    offset = (step - 1) * GROUPS * 2 + retry * GROUPS
                    numbers = TRAIN[offset:offset+GROUPS]
                    train_jobs = [(number, 862500000 + (offset + i) * GROUP + j)
                                  for i, number in enumerate(numbers) for j in range(GROUP)]
                    rows = await collect(sampler, mode, train_jobs, version, folder / f"draw-{retry}", meter)
                    hits.extend(rows)
                    groups = [rows[i * GROUP:(i + 1) * GROUP] for i in range(GROUPS)]
                    episodes, advantages, audits = group_credit(groups)
                    chunks = native.split_records(episodes, advantages, CONFIG["backward_token_budget"],
                                                 CONFIG["backward_max_records"]) if any(episodes) else []
                    if chunks:
                        break
                if not chunks:
                    status("constant-rewards", step=step)
                    break

                async def restore(_policy_version):
                    await backend.close(False)
                    backend.service = None
                    await coin.require_training_slot()
                    state = coin.read(resume_path)["weights"] if resume_path.exists() else initial["state"]
                    backend.service = tinker.ServiceClient(display_name=CONFIG["display_name"] + " recovery")
                    await meter.wait(backend.service.create_training_client_from_state_with_optimizer(state))

                status("native-ppo-and-adam", step=step, mixed_groups=len(audits))
                loss, optimizer = await native.guarded_update(
                    trainer, chunks, CONFIG, version, restore, pipeline_depth=4, await_call=meter.wait,
                )
                row = dict(step=step, rolls=summarize(hits), mixed_groups=len(audits), credit=audits,
                           backward=loss, optimizer=optimizer.model_dump(mode="json"))
                coin.save(folder / "result.json", row)
                history = [*history, row]
                if step % 4 == 0:
                    status("saving-training-state", step=step)
                    await verify_capacity(meter, 2)
                    saved = await meter.wait(trainer.save_state(f"xml-step-{step:02d}", ttl_seconds=604800))
                    coin.save(resume_path, dict(weights=saved.path, step=step, trajectory=history))
                if step < UPDATES:
                    status("publishing-ephemeral-snapshot", step=step)
                    sampler = await meter.wait(trainer.save_weights_and_get_sampling_client())
                    version = f"{trainer.model_id}/snapshot-step-{step}"
            status("final-evaluation", completed=len(history))
            await verify_capacity(meter, 1)
            receipt_path = OUT / "final-sampler.json"
            if receipt_path.exists():
                receipt = coin.read(receipt_path)
                if receipt["completed"] != len(history):
                    raise RuntimeError("Saved final sampler is from a different step")
            else:
                final_snapshot = await meter.wait(trainer.save_weights_for_sampler("xml-copy-final", ttl_seconds=604800))
                receipt = dict(path=final_snapshot.path, completed=len(history))
                coin.save(receipt_path, receipt)
            sampler = await meter.wait(backend.service.create_sampling_client(model_path=receipt["path"]))
            after = await collect(sampler, mode, jobs, receipt["path"], OUT / "final", meter)
            assert [(row["number"], row["seed"]) for row in before] == [(row["number"], row["seed"]) for row in after]
            improved = sum(not a["clean_copy"] and b["clean_copy"] for a,b in zip(before,after,strict=True))
            regressed = sum(a["clean_copy"] and not b["clean_copy"] for a,b in zip(before,after,strict=True))
            flips = improved + regressed
            pvalue = min(1., 2 * sum(math.comb(flips, i) for i in range(min(improved,regressed)+1)) / 2**flips)
            coin.save(OUT / "report.json", dict(before=summarize(before), after=summarize(after),
                      updates=len(history), trajectory=history, mode=mode,
                      paired=dict(improved=improved, regressed=regressed, two_sided_p=pvalue),
                      checkpoint=receipt["path"], source=coin.digest(Path(__file__))))
            status("complete", completed=len(history))
            success = True
        finally:
            await coin.close_completed(backend, success, OUT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if args.run:
        try:
            asyncio.run(run())
        except BaseException as exc:
            coin.save(OUT / "interruption.json", dict(error=type(exc).__name__, reason=str(exc), at=time.time()))
            raise
    else:
        validate_sources()
        for mode in SYSTEMS:
            for n in (-42, 0, 5000):
                input_ids(mode, n)
        assert RENDERER.tokenizer.decode([MESSAGE_END]) == "<|end_message|>"
        assert RENDERER.tokenizer.decode([SAMPLING_END]) == "<|content_model_end_sampling|>"
        ids = RENDERER.tokenizer.encode_ordinary("<answer>42</answer>")
        assert visible_answer([*ids, MESSAGE_END, SAMPLING_END]) == "<answer>42</answer>"
        assert score("<answer>42</answer>", 42)["reward"] == 1.3
        assert math.isclose(score("<answer>41</answer>", 42)["reward"], .3)
        assert score("<answer>42</answer> extra", 42)["reward"] == 1.2
        assert score("42", 42)["reward"] == 0.
        print("Verified held-out separation, prompt rendering, and Berkeley reward cases.")
