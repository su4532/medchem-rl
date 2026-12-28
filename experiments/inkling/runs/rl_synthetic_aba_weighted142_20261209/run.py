"""Train Inkling on a single weighted reward per A B A sequence."""
import argparse
import asyncio
from collections import Counter
import fcntl
import importlib.util
import itertools
import math
from pathlib import Path
from statistics import mean
import time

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
CONFIG = dict(coin.C, display_name="A B A weighted 1-4-2 reward positive control",
              learning_rate=3e-6, max_new_tokens=3)
TARGET = "ABA"
POSITION_WEIGHTS = (1, 4, 2)
SYSTEM = "Output exactly three uppercase letters separated by single spaces. Each letter must be either A or B. Output only the letters."
PROMPTS = (
    "Imagine three independent fair coin flips. Write A for heads and B for tails.",
    "Imagine three independent fair coin flips. Write B for heads and A for tails.",
    "Select any three letters independently. B and A are equally acceptable at every position.",
    "Make three independent choices. At each position choose B or A. Repeating the same letter is allowed.",
    "Choose three letters without deliberately alternating. Each position has the same two options.",
    "Choose any valid sequence. B A A and A B B are examples of the required format.",
    "Your previous answer was A A B. Make a fresh independent choice of three letters.",
    "Choose a string of three letters. Pick B or A, then B or A, then B or A.",
)
UPDATES = 8
GROUP = 8
GROUP_ATTEMPTS = 3
EVAL = 48
SHORT_TTL = 7200
STATUS = OUT / "progress.json"


def status(phase, **details):
    coin.save(STATUS, dict(phase=phase, at=time.time(), **details))


def prompt_data(user_text):
    observed = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_text}]
    renderer = renderers.Inkling2(effort=CONFIG["effort"])
    tokenizer = renderer.tokenizer
    template_ids = {}
    for text in ("A B A", "B A B"):
        messages = chat.MessageList.from_openai_chat_dicts([*observed, {"role": "assistant", "content": text}])
        sample, = renderer.render_for_sft(messages)
        template_ids[text] = token_spans_to_tinker_model_input(sample.input_token_spans).to_ints()
    different = [i for i, (a, b) in enumerate(zip(*template_ids.values(), strict=True)) if a != b]
    first = different[0]
    prompt = template_ids["A B A"][:first]
    assert different == list(range(first, first + 3))
    assert tokenizer.decode(prompt).endswith("<|message_model|><|content_text|>")
    assert all(message["content"] in tokenizer.decode(prompt) for message in observed)
    choices = {}
    for letters in itertools.product("AB", repeat=3):
        visible = " ".join(letters)
        for text in (visible, " " + visible):
            ids = tuple(tokenizer.encode_ordinary(text))
            assert len(ids) == 3 and tokenizer.decode(list(ids)) == text
            choices[ids] = "".join(letters)
    assert choices[tuple(template_ids["A B A"][first:first + 3])] == TARGET
    assert len(choices) == 16
    return observed, prompt, choices


def reward(label):
    if label is None:
        return 0.
    return sum(weight for a, b, weight in zip(label, TARGET, POSITION_WEIGHTS, strict=True) if a == b) / sum(POSITION_WEIGHTS)


def summarize(rows):
    counts = Counter(row["label"] or "invalid" for row in rows)
    n = len(rows)
    return dict(
        samples=n, exact=counts[TARGET], exact_rate=counts[TARGET] / n,
        valid=n - counts["invalid"], positional_reward=mean(row["reward"] for row in rows),
        position_accuracy=[
            sum(row["label"] is not None and row["label"][i] == letter for row in rows) / n
            for i, letter in enumerate(TARGET)
        ],
        counts=dict(counts),
    )


async def prob_rows(sampler, prompt, choices, meter):
    async def measure(ids):
        item = tinker.ModelInput.from_ints(prompt + list(ids))
        values = (await meter.wait(sampler.compute_logprobs(item, prompt_logprobs_last_n=3)))[-3:]
        if len(values) != 3 or any(value is None or not math.isfinite(value) for value in values):
            raise RuntimeError("Missing target-token likelihoods")
        return dict(token_ids=ids, logprobs=values, probability=math.exp(sum(values)), label=choices[ids])

    return await asyncio.gather(*(measure(ids) for ids in choices))


async def probability(sampler, prompt, choices, meter):
    target = await prob_rows(sampler, prompt, {ids: label for ids, label in choices.items() if label == TARGET}, meter)
    return dict(exact_probability=math.fsum(item["probability"] for item in target), encodings=target)


async def screen(initial, meter):
    selected_path = OUT / "selected-prompt.json"
    if selected_path.exists():
        return coin.read(selected_path)
    await coin.require_training_slot()
    service = tinker.ServiceClient(display_name=CONFIG["display_name"] + " prompt screening")
    ok = False
    try:
        sampler = await meter.wait(service.create_sampling_client(model_path=initial["sampler"]))
        status("screening-prompts")
        support = []
        for start in range(0, len(PROMPTS), 4):
            candidates = PROMPTS[start:start+4]
            tokens = [prompt_data(text)[1:] for text in candidates]
            scored = await asyncio.gather(*(probability(sampler, ids, choices, meter) for ids, choices in tokens))
            support.extend(dict(prompt=text, **p) for text,p in zip(candidates, scored, strict=True))
        coin.save(OUT / "target-support.json", support)
        shortlisted = sorted(support, key=lambda row: abs(row["exact_probability"] - .25))[:4]
        detailed = []
        for row in shortlisted:
            _, ids, choices = prompt_data(row["prompt"])
            likelihoods = await prob_rows(sampler, ids, choices, meter)
            valid_mass = math.fsum(item["probability"] for item in likelihoods)
            marginal = [math.fsum(item["probability"] for item in likelihoods if item["label"][i] == letter)
                        / valid_mass for i, letter in enumerate(TARGET)]
            detailed.append(dict(**row, valid_mass=valid_mass, marginal=marginal,
                                 mixed_position_score=min(min(p, 1 - p) for p in marginal), rows=likelihoods))
        coin.save(OUT / "prompt-screen.json", detailed)
        eligible = [row for row in detailed if row["valid_mass"] >= .8 and .04 <= row["exact_probability"] <= .75]
        if not eligible:
            raise RuntimeError("No prompt left usable success and failure support")
        choice = max(eligible, key=lambda row: row["mixed_position_score"])
        coin.save(selected_path, {key: value for key,value in choice.items() if key not in ("rows", "encodings")})
        ok = True
        return coin.read(selected_path)
    finally:
        await meter.wait(service.close("success" if ok else "errored"))


async def sample(sampler, prompt, choices, checkpoint, seeds, folder, meter):
    folder.mkdir(parents=True, exist_ok=True)
    model_input = tinker.ModelInput.from_ints(prompt)
    limit = asyncio.Semaphore(GROUP)

    async def one(seed):
        path = folder / f"{seed}.json"
        if path.exists():
            row = coin.read(path)
            if (row["behavior_version"] != checkpoint or row["input_ids"] != prompt
                    or row["seed"] != seed or row["reward"] != reward(row["label"])):
                raise RuntimeError("Saved sample does not match its policy and evaluator")
            return row
        params = tinker.SamplingParams(max_tokens=3, temperature=1., top_p=1., top_k=-1, seed=seed)
        async with limit:
            response = await meter.wait(sampler.sample(
                prompt=model_input, num_samples=1, sampling_params=params,
            ))
        raw = coin.sample_json(response)
        generated, = raw["sequences"]
        ids = generated["tokens"]
        logps = generated["logprobs"]
        if not ids or len(ids) != len(logps) or any(not math.isfinite(p) for p in logps):
            raise RuntimeError("Rollout is missing its behavior likelihoods")
        label = choices.get(tuple(ids))
        row = dict(behavior_version=checkpoint, seed=seed, input_ids=prompt,
                   output_ids=ids, sampling_logps=logps, label=label, reward=reward(label),
                   turn=0, assay_index=0, raw=raw, sampling_params=params.model_dump(mode="json"))
        coin.save(path, row)
        return row

    return await asyncio.gather(*(one(seed) for seed in seeds))


async def verify_capacity(meter, extra):
    caps = await meter.wait(tinker.RestClient().get_server_capabilities())
    if coin.FREE_MODEL not in str(caps):
        raise RuntimeError("Configured free model is unavailable")
    usage = await meter.wait(tinker.AdminClient().get_current_checkpoint_storage_usage())
    count = sum(item.checkpoint_count for item in usage.data)
    bytes_used = sum(item.size_bytes for item in usage.data)
    if usage.effective_rate_usd_per_gigabyte_month != 0 or count + extra >= 100 or bytes_used >= 95_000_000_000:
        raise RuntimeError(f"Free checkpoint headroom insufficient for {extra} saves from {count}")


def source_check():
    for root in (coin.REFERENCE, COIN):
        for name, expected in coin.read(root / "frozen-hashes.json").items():
            if coin.digest(root / name) != expected:
                raise RuntimeError(f"Frozen dependency drift in {root.name}/{name}")


async def evaluate(sampler, prompt, choices, version, meter, condition):
    folder = OUT / condition
    p = await probability(sampler, prompt, choices, meter)
    rows = await sample(sampler, prompt, choices, version, range(812600000, 812600000 + EVAL), folder, meter)
    summary = dict(**summarize(rows), target_likelihood=p, behavior_version=version)
    coin.save(folder / "summary.json", summary)
    return summary, rows


async def run():
    with (OUT / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (OUT / "report.json").exists():
            return
        source_check()
        initial = coin.read(coin.REFERENCE / "private/shared-initial.json")
        meter = coin.Meter(OUT / "usage.json", 1)
        await verify_capacity(meter, 0)
        selection = await screen(initial, meter)
        messages, prompt, choices = prompt_data(selection["prompt"])
        baseline_plan = dict(messages=messages, prompt_ids=prompt, target=TARGET, target_reward=1.,
                             reward="Single sequence reward: weighted position matches (1, 4, 2) / 7",
                             position_weights=list(POSITION_WEIGHTS),
                             initial=initial, config=CONFIG, updates=UPDATES, group=GROUP, eval_samples=EVAL,
                             source=coin.digest(Path(__file__)))
        if (OUT / "plan.json").exists() and coin.read(OUT / "plan.json") != baseline_plan:
            raise RuntimeError("Run plan does not match saved experiment")
        coin.save(OUT / "plan.json", baseline_plan)
        backend = coin.NativeBackend(CONFIG, meter)
        resume_path = OUT / "resume.json"
        resume = coin.read(resume_path) if resume_path.exists() else dict(
            updates=0, weights=initial["state"], sampler=initial["sampler"], history=[],
        )
        await verify_capacity(meter, (UPDATES - resume["updates"]) + (UPDATES - resume["updates"]) // 2)
        await coin.require_training_slot()
        backend.service = tinker.ServiceClient(display_name=CONFIG["display_name"])
        success = False
        try:
            status("baseline")
            baseline_sampler = await meter.wait(backend.service.create_sampling_client(model_path=initial["sampler"]))
            baseline, initial_rows = await evaluate(baseline_sampler, prompt, choices, initial["sampler"], meter, "baseline")
            status("restoring-trainer", completed=resume["updates"], baseline=baseline["exact_rate"])
            client = await meter.wait(backend.service.create_training_client_from_state_with_optimizer(resume["weights"]))
            info = client.get_info().model_dump(mode="json")
            if info["model_data"]["model_name"] != coin.FREE_MODEL or info["lora_rank"] != CONFIG["rank"]:
                raise RuntimeError("Unexpected training model")
            attempt = OUT / "training" / client.model_id.replace(":", "-")
            coin.save(attempt / "model.json", info)
            version = resume["sampler"]
            sampler = baseline_sampler if version == initial["sampler"] else await meter.wait(
                backend.service.create_sampling_client(model_path=version)
            )
            history = resume["history"]
            for step in range(resume["updates"] + 1, UPDATES + 1):
                step_folder = attempt / f"step-{step:02d}"
                data = None
                for trial in range(GROUP_ATTEMPTS):
                    status("rollout", step=step, attempt=trial + 1)
                    start = 813000000 + step * 128 + trial * GROUP
                    group = await sample(sampler, prompt, choices, version, range(start, start + GROUP),
                                         step_folder / f"draw-{trial}", meter)
                    coin.save(step_folder / f"draw-{trial}-summary.json", summarize(group))
                    if len({row["reward"] for row in group}) > 1:
                        data = group
                        break
                if data is None:
                    status("ended-with-constant-rewards", step=step)
                    break
                episodes = [[row] for row in data]
                outcomes = [{"environment_id": "aba", "immediate_rewards": [row["reward"]]} for row in data]
                advantages, credit = coin.turn_advantages(outcomes, episodes, assignment="terminal")
                chunks = native.split_records(episodes, advantages, CONFIG["backward_token_budget"],
                                              CONFIG["backward_max_records"])
                coin.save(step_folder / "credit.json", credit)

                async def restore(_policy_version):
                    await backend.close(False)
                    backend.service = None
                    await coin.require_training_slot()
                    state = coin.read(resume_path)["weights"] if resume_path.exists() else initial["state"]
                    backend.service = tinker.ServiceClient(display_name=CONFIG["display_name"] + " recovery")
                    await meter.wait(backend.service.create_training_client_from_state_with_optimizer(state))

                status("native-ppo-and-adam", step=step)
                loss, optimizer = await native.guarded_update(
                    client, chunks, CONFIG, version, restore, pipeline_depth=4, await_call=meter.wait,
                )
                coin.save(step_folder / "optimizer.json", dict(loss=loss, optimizer=optimizer.model_dump(mode="json")))
                status("publishing", step=step)
                await verify_capacity(meter, 1 + (step % 2 == 0))
                snapshot = await meter.wait(client.save_weights_for_sampler(
                    f"aba-{step:02d}", ttl_seconds=604800 if step == UPDATES else SHORT_TTL,
                ))
                version = snapshot.path
                sampler = await meter.wait(backend.service.create_sampling_client(model_path=version))
                p = await probability(sampler, prompt, choices, meter)
                result = dict(step=step, policy=version, accepted_rollouts=summarize(data), target_likelihood=p)
                history = [*history, result]
                coin.save(step_folder / "result.json", result)
                if step % 2 == 0:
                    saved = await meter.wait(client.save_state(
                        f"aba-{step:02d}-optimizer", ttl_seconds=604800 if step == UPDATES else SHORT_TTL,
                    ))
                    coin.save(resume_path, dict(updates=step, weights=saved.path, sampler=version, history=history))
            status("final-evaluation", completed=len(history))
            final, final_rows = await evaluate(sampler, prompt, choices, version, meter, "final")
            assert [row["seed"] for row in final_rows] == [row["seed"] for row in initial_rows]
            flips = Counter((left["label"] == TARGET, right["label"] == TARGET)
                            for left, right in zip(initial_rows, final_rows, strict=True))
            better, worse = flips[False, True], flips[True, False]
            discordant = better + worse
            p_exact = min(1., 2 * sum(math.comb(discordant, i) for i in range(min(better, worse) + 1)) / 2**discordant)
            coin.save(OUT / "report.json", dict(baseline=baseline, final=final, updates=len(history),
                      trajectory=history, paired=dict(toward=better, away=worse, two_sided_p=p_exact),
                      source=coin.digest(Path(__file__))))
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
        source_check()
        selected = coin.read(OUT / "selected-prompt.json")
        messages, prompt, choices = prompt_data(selected["prompt"])
        control = coin.read(ROOT.parent / "rl_synthetic_aba_positive_control_20261209/results/partial-credit/plan.json")
        assert messages == control["messages"] and prompt == control["prompt_ids"]
        assert {k: v for k, v in CONFIG.items() if k != "display_name"} == {
            k: v for k, v in control["config"].items() if k != "display_name"}
        assert (UPDATES, GROUP, EVAL) == (control["updates"], control["group"], control["eval_samples"])
        assert reward("ABA") == 1 and reward("AAB") == 1 / 7
        assert reward("ABB") == 5 / 7 and reward("BAB") == 0 and reward(None) == 0
        assert sorted(set(map(reward, choices.values()))) == [i / 7 for i in range(8)]
        print(f"Matched {len(prompt)} prompt tokens, training config, and eight unique scalar sequence rewards.")
