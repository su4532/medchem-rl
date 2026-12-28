"""Effort-zero SFT on the exact one-assay RORγ RL prefix."""
import argparse
import asyncio
import fcntl
import importlib.util
import json
import math
from pathlib import Path
import random
import statistics
import time

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
RL = ROOT.parent / "rl_rorgamma_late_prefix_one_assay_20261209"
spec = importlib.util.spec_from_file_location("late_prefix_rl", RL / "run.py")
rl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rl)
from provider import render
from tml_renderers import chat, renderers
from tml_renderers.tinker import token_spans_to_tinker_model_input, training_example_to_tinker_model_input_and_weights

tinker = rl.tinker
C = dict(rl.C, display_name="RORgamma late-prefix SFT", effort=0., learning_rate=1e-4)
EVAL_SEEDS = rl.EVAL_SEEDS
UPDATES = 6
BATCH = 8
RANK = C["rank"]
WRITE_SEEDS = [range(829150000, 829150012), range(829150100, 829150112)]


def status(phase, **details):
    rl.save(OUT / "progress.json", dict(phase=phase, updated_at=time.time(), **details))


def completion(action):
    return json.dumps(action, ensure_ascii=False, separators=(",", ":"))


class Choice(rl.Choice):
    def __init__(self, prefix, effort, prefill, teacher=None):
        self.observation = prefix["observation"]
        self.legal = {o["compound_id"] for o in self.observation["available_choices"]}
        self.elite = set(prefix["eligible_elites"])
        self.renderer = renderers.Inkling2(effort=effort)
        config = dict(C, effort=effort)
        self.messages, self.prompt, self.parser = render(self.renderer, self.observation, config)
        if teacher is not None:
            self.messages = [*self.messages, dict(role="user", content=(
                f"For this demonstration, the assay choice is already made: compound_id {teacher}. "
                "Write a single prospective rationale for that choice using the structures and measurements "
                "already visible. The selected compound's activity is unknown. Avoid claims about its true "
                "potency or unobserved results. Return the usual JSON assay action for the given ID."))]
            messages = chat.MessageList.from_openai_chat_dicts(self.messages)
            spans, self.parser = self.renderer.render_for_completion(messages)
            self.prompt = token_spans_to_tinker_model_input(spans)
            assert all(m["content"] in self.renderer.tokenizer.decode(self.prompt.to_ints()) for m in self.messages)
        self.ids = self.prompt.to_ints()
        self.prefill = []
        if prefill:
            outputs = [self.render_answer(text)[0] for text in ("Example first.", "Different example.")]
            start = len(self.ids)
            index = next(i for i, (a, b) in enumerate(zip(*outputs)) if a != b)
            self.prefill = outputs[0][start:index]
            assert self.renderer.tokenizer.decode(self.prefill) == "<|message_model|><|content_text|>"
            self.ids = self.ids + self.prefill
            self.prompt = tinker.ModelInput.from_ints(self.ids)

    def render_answer(self, text):
        messages = chat.MessageList.from_openai_chat_dicts([*self.messages, dict(role="assistant", content=text)])
        example, = self.renderer.render_for_sft(messages)
        prompt, weights = training_example_to_tinker_model_input_and_weights(example)
        tokens = prompt.to_ints()
        return tokens, weights

    def score(self, seq):
        if seq["stop_reason"] != "stop":
            return super().score(seq)
        return super().score(dict(seq, tokens=self.prefill + seq["tokens"]))


def load_inputs():
    parent = RL / "results"
    selected = rl.read(parent / "private/selection.json")
    prefix = rl.read(parent / "private/verified-prefixes.json")[selected["prefix"]]
    target = selected["target"]
    prior = rl.read(parent / "report.json")
    baseline = rl.read(parent / "baseline" / f"{EVAL_SEEDS[0]}.json")
    original = rl.Choice(prefix)
    assert target == prior["target"] and target in original.elite
    assert original.ids == baseline["input_ids"]
    assert len(original.legal) == 47 and original.observation["measurements_remaining"] == 1
    return prefix, target


def make_datum(choice, action):
    assert not choice.prefill
    text = completion(action)
    tokens, weights = choice.render_answer(text)
    assert tokens[:len(choice.ids)] == choice.ids
    assert all(w == 0. for w in weights[:len(choice.ids)])
    assert all(w == 1. for w in weights[len(choice.ids):])
    assert choice.score(dict(tokens=tokens[len(choice.ids):], stop_reason="stop"))["picked"] == action["compound_id"]
    return tinker.Datum(model_input=tinker.ModelInput.from_ints(tokens[:-1]),
                        loss_fn_inputs={"target_tokens": tokens[1:], "weights": weights[1:]})


def offline(prefix, target, sft, prefill, default):
    assert sft.messages == prefill.messages == default.messages == rl.Choice(prefix).messages
    assert sft.ids + prefill.prefill == prefill.ids and not default.prefill
    assert "Thinking effort level: 0.9" in default.renderer.tokenizer.decode(default.ids)
    assert "Thinking effort level: 0" in sft.renderer.tokenizer.decode(sft.ids)
    action = dict(action="assay", compound_id=target, rationale="Test whether this available analog retains activity.")
    tokens, _ = sft.render_answer(completion(action))
    assert prefill.score(dict(tokens=tokens[len(prefill.ids):], stop_reason="stop"))["picked"] == target
    datum = make_datum(sft, action)
    return dict(history=prefix["history_sha256"], source=prefix["source"], source_sha256=prefix["source_sha256"],
                sft_prompt_tokens=len(sft.ids), prefill_prompt_tokens=len(prefill.ids), default_prompt_tokens=len(default.ids),
                sample_target_tokens=sum(datum.loss_fn_inputs["weights"].tolist()), prefill_tokens=prefill.prefill,
                sft_effort=0., default_effort=.9, seeds=EVAL_SEEDS, updates=UPDATES, batch_size=BATCH,
                learning_rate=C["learning_rate"], rank=RANK, source_code_sha256=rl.digest(__file__))


async def demonstrations(base, prefix, target, sft):
    path = OUT / "private" / "demonstrations.json"
    if path.exists():
        return rl.read(path)
    teacher = Choice(prefix, 0., True, teacher=target)
    examples = {}
    for i, seeds in enumerate(WRITE_SEEDS, 1):
        status("writing-rationales", batch=i)
        rows = await rl.collect(base, teacher, seeds, rl.FREE_MODEL, OUT / f"rationale-generation-{i}")
        for row in rows:
            if row["picked"] != target:
                continue
            action = rl.parse(row["text"])
            rationale = action["rationale"]
            if rationale in examples:
                continue
            make_datum(sft, action)
            examples[rationale] = dict(seed=row["seed"], action=action)
        if len(examples) >= BATCH:
            break
    if len(examples) < 4:
        raise RuntimeError("Fewer than four distinct valid demonstrations")
    data = list(examples.values())
    rl.save(path, data)
    return data


async def fit(service, choice, examples):
    final_path = OUT / "final-sampler.json"
    if final_path.exists():
        return rl.read(final_path)
    resume_path = OUT / "resume.json"
    resume = rl.read(resume_path) if resume_path.exists() else dict(state=None, steps=[])
    trainer = await rl.trainer_for(service, resume["state"])
    info = trainer.get_info().model_dump(mode="json")
    assert info["model_data"]["model_name"] == rl.FREE_MODEL and info["lora_rank"] == RANK
    rl.save(OUT / "training" / trainer.model_id.replace(":", "-") / "provider-info.json", info)
    data = [make_datum(choice, ex["action"]) for ex in examples]
    steps = list(resume["steps"])
    for step in range(len(steps)+1, UPDATES+1):
        status("sft-cross-entropy", step=step, updates=UPDATES, demonstrations=len(examples))
        rng = random.Random(829155000+step)
        ids = rng.sample(range(len(data)), min(len(data), BATCH))
        batch = [data[i] for i in ids]
        target_tokens = sum(sum(d.loss_fn_inputs["weights"].tolist()) for d in batch)
        start = time.monotonic()
        loss = await rl.wait(trainer.forward_backward(batch, loss_fn="cross_entropy"))
        loss_sum = loss.metrics["loss:sum"]
        if not math.isfinite(loss_sum) or loss_sum <= 0:
            raise RuntimeError("Invalid supervised loss")
        status("sft-optimizer", step=step, mean_loss=loss_sum/target_tokens)
        optimizer = await rl.wait(trainer.optim_step(tinker.AdamParams(learning_rate=C["learning_rate"],
            beta1=C["adam_beta1"], beta2=C["adam_beta2"], eps=C["adam_eps"], weight_decay=C["weight_decay"],
            grad_clip_norm=C["grad_clip_norm"])))
        grad = optimizer.metrics["unclipped_grad_l2:mean"]
        if not math.isfinite(grad) or grad <= 0:
            raise RuntimeError("Invalid supervised gradient")
        row = dict(step=step, mean_loss=loss_sum/target_tokens, gradient_norm=grad, target_tokens=target_tokens,
                   demonstration_seeds=[examples[i]["seed"] for i in ids], seconds=time.monotonic()-start)
        steps.append(row)
        rl.save(OUT / "training" / trainer.model_id.replace(":", "-") / f"step-{step:02d}.json", row)
        if step in (UPDATES//2, UPDATES):
            status("saving-sft-state", step=step)
            await rl.requirement_checks(2)
            state = await rl.wait(trainer.save_state(f"late-prefix-sft-step-{step:02d}", ttl_seconds=rl.TTL))
            resume = dict(state=state.path, steps=steps)
            rl.save(resume_path, resume)
    status("saving-sft-sampler", step=len(steps))
    await rl.requirement_checks(1)
    sampler = await rl.wait(trainer.save_weights_for_sampler("late-prefix-sft-final", ttl_seconds=rl.TTL))
    final = dict(sampler=sampler.path, state=resume["state"], steps=steps, demonstrations=len(examples))
    rl.save(final_path, final)
    return final


def summarize(rows, choice, target):
    return dict(**rl.counts(rows, choice, target), median_output_tokens=statistics.median(len(r["output_ids"]) for r in rows),
        reasoning_responses=sum(any(message.get("reasoning_content") for message in row.get("parsed_messages", []))
                                for row in rows))


def compare(base, trained, choice, target):
    pairs = list(zip(base, trained, strict=True))
    assert [a["seed"] for a, _ in pairs] == EVAL_SEEDS
    assert all(a["seed"] == b["seed"] and a["input_ids"] == b["input_ids"]
               and a["sampling_params"] == b["sampling_params"] for a,b in pairs)
    toward = sum(a["picked"] != target and b["picked"] == target for a,b in pairs)
    away = sum(a["picked"] == target and b["picked"] != target for a,b in pairs)
    flips = toward + away
    p = min(1., 2 * sum(math.comb(flips, k) for k in range(min(toward, away)+1)) / 2**flips)
    return dict(base=summarize(base, choice, target), sft=summarize(trained, choice, target),
                change_pp=100*(toward-away)/len(pairs), flips_toward=toward, flips_away=away, paired_exact_p=p)


async def run(prefix, target, sft, prefill, default, plan, resume_evaluation=False):
    started = time.monotonic()
    await rl.requirement_checks(0 if resume_evaluation else 3, check_training=True)
    service = tinker.ServiceClient(display_name=C["display_name"])
    ok = False
    try:
        base = await rl.wait(service.create_sampling_client(base_model=rl.FREE_MODEL))
        examples = await demonstrations(base, prefix, target, sft)
        if resume_evaluation:
            resume = rl.read(OUT / "resume.json")
            if len(resume["steps"]) != UPDATES:
                raise RuntimeError("Evaluation recovery requires the final optimizer checkpoint")
            status("restoring-final-state-for-ephemeral-evaluation", step=UPDATES)
            trainer = await rl.trainer_for(service, resume["state"])
            info = trainer.get_info().model_dump(mode="json")
            assert info["model_data"]["model_name"] == rl.FREE_MODEL and info["lora_rank"] == RANK
            trained = await rl.wait(trainer.save_weights_and_get_sampling_client())
            final = dict(sampler=None, state=resume["state"], steps=resume["steps"],
                         demonstrations=len(examples), sampler_kind="ephemeral")
            version = resume["state"] + "#ephemeral-sampler"
            rl.save(OUT / "ephemeral-sampler-receipt.json", dict(**final, behavior_version=version,
                restored_trainer_id=trainer.model_id, source_code_sha256=rl.digest(__file__)))
        else:
            final = await fit(service, sft, examples)
            trained = await rl.wait(service.create_sampling_client(model_path=final["sampler"]))
            version = final["sampler"]
        results = {}
        for label, choice in (("prefill-effort-zero", prefill), ("default-effort", default)):
            folder = OUT / label
            status("evaluation", mode=label, policy="sft", samples=len(EVAL_SEEDS))
            after = await rl.collect(trained, choice, EVAL_SEEDS, version, folder / "sft")
            rl.save(folder / "sft-summary.json", summarize(after, choice, target))
            status("evaluation", mode=label, policy="base", samples=len(EVAL_SEEDS))
            before = await rl.collect(base, choice, EVAL_SEEDS, rl.FREE_MODEL, folder / "base")
            results[label] = compare(before, after, choice, target)
            rl.save(folder / "comparison.json", results[label])
        rl.save(OUT / "report.json", dict(plan=plan, target=target, evaluations=results, **final,
                                         elapsed_seconds=time.monotonic()-started))
        status("complete")
        ok = True
    finally:
        try:
            await asyncio.wait_for(service.close("success" if ok else "errored"), 30)
        except (TimeoutError, tinker.APIError) as error:
            rl.save(OUT / "session-close.json", dict(error=str(error)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_mutually_exclusive_group()
    command.add_argument("--run", action="store_true")
    command.add_argument("--resume-evaluation", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    with (OUT / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (OUT / "report.json").exists():
            return
        prefix, target = load_inputs()
        sft, prefill, default = Choice(prefix, 0., False), Choice(prefix, 0., True), Choice(prefix, .9, False)
        plan = offline(prefix, target, sft, prefill, default)
        path = OUT / "preflight.json"
        if args.run or args.resume_evaluation:
            frozen = rl.read(path)
            runtime_plan = dict(plan, source_code_sha256=frozen["source_code_sha256"]) if args.resume_evaluation else plan
            if frozen != runtime_plan:
                raise RuntimeError("Offline preflight no longer matches the launch")
            try:
                asyncio.run(run(prefix, target, sft, prefill, default, frozen, args.resume_evaluation))
            except Exception as error:
                status("interrupted", reason=str(error), error_type=type(error).__name__)
                raise
        else:
            rl.save(path, plan)
            print({key: value for key, value in plan.items() if key != "seeds"})


if __name__ == "__main__":
    main()
