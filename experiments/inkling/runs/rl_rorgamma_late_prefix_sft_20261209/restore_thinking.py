"""Measure how many successful thinking-prefill demos restore spontaneous thinking."""
import argparse
import asyncio
import fcntl
import math
import random
import time

import eval_thinking_prefill_low_effort as low

rl, sft, audit = low.rl, low.sft, low.original
tinker = sft.tinker
OUT = sft.OUT / "restore-thinking"
DOSES = (1, 2, 3, 4, 8, 16)
EVAL_SEEDS = list(range(829162000, 829162064))
MIN_THINKING_TOKENS = 32
MIN_SUCCESSES = 58
LR = 1e-4


def status(phase, **fields):
    rl.save(OUT / "progress.json", dict(phase=phase, updated_at=time.time(), **fields))


def prepare():
    plain, thinking, original_plan = low.prepare()
    folder = low.OUT / "thinking"
    source_report = rl.read(low.OUT / "report.json")
    assert source_report["plan"] == original_plan
    assert set(EVAL_SEEDS).isdisjoint(original_plan["seeds"])
    records = []
    unique_answers = set()
    for seed in original_plan["seeds"]:
        path = folder / f"{seed}.json"
        row = rl.read(path)
        assert row["input_ids"] == thinking.ids and row["behavior_version"] == original_plan["state"] + "#ephemeral-sampler"
        assert row["sampling_params"]["max_tokens"] == low.CAP
        if row["picked"] != original_plan["target"] or row["failure"] is not None:
            continue
        completion = tuple(thinking.prefill + row["output_ids"])
        if completion in unique_answers or audit.thinking_tokens(completion) < MIN_THINKING_TOKENS:
            continue
        assert plain.score(dict(tokens=list(completion), stop_reason="stop"))["picked"] == original_plan["target"]
        unique_answers.add(completion)
        records.append(dict(seed=seed, completion=list(completion), source_sha256=rl.digest(path)))
    if len(records) < max(DOSES):
        raise RuntimeError("Insufficient distinct successful thinking-prefill demonstrations")
    random.Random(8291621).shuffle(records)
    demos = records[:max(DOSES)]
    plan = dict(
        checkpoint=original_plan["state"], target=original_plan["target"], prefix=original_plan["prefix"],
        effort=low.EFFORT, cap=low.CAP, eligible_demonstrations=len(records), training_seeds=[r["seed"] for r in demos],
        training_hashes=[r["source_sha256"] for r in demos], eval_seeds=EVAL_SEEDS, cumulative_doses=list(DOSES),
        minimum_thinking_tokens=MIN_THINKING_TOKENS, minimum_qualified_rollouts=MIN_SUCCESSES,
        learning_rate=LR, optimizer="fresh AdamW", source_sha256=rl.digest(__file__),
    )
    return plain, plan, demos


def datum(prompt, continuation):
    assert continuation[:2] == [audit.MODEL, audit.THINK] and continuation[-1] == audit.STOP
    assert len(prompt) + len(continuation) <= sft.C["max_sequence_tokens"]
    all_ids = prompt + continuation
    # The previously prefilled opening marker is part of the supervised target.
    weights = [0.] * (len(prompt)-1) + [1.] * len(continuation)
    ids = all_ids[1:]
    assert ids[len(prompt)-1:len(prompt)+1] == [audit.MODEL, audit.THINK]
    return tinker.Datum(model_input=tinker.ModelInput.from_ints(all_ids[:-1]),
                        loss_fn_inputs={"target_tokens": ids, "weights": weights})


def summarize(rows, choice, target):
    return dict(**audit.stats(rows, [], choice, target),
                qualified=sum(audit.thinking_tokens(r["output_ids"]) >= MIN_THINKING_TOKENS
                              and r["picked"] is not None for r in rows))


async def measure(trainer, choice, plan, dose):
    folder = OUT / f"dose-{dose:02d}"
    status("publishing-ephemeral-sampler", demonstrations=dose)
    sampler = await rl.wait(trainer.save_weights_and_get_sampling_client())
    status("evaluating-without-prefill", demonstrations=dose, seeds=len(EVAL_SEEDS))
    start = time.monotonic()
    rows = await rl.collect(sampler, choice, EVAL_SEEDS, f"{trainer.model_id}/dose-{dose:02d}", folder / "eval")
    assert [r["seed"] for r in rows] == EVAL_SEEDS and not choice.prefill
    result = dict(**summarize(rows, choice, plan["target"]), demonstrations=dose,
                  evaluation_seconds=time.monotonic()-start)
    rl.save(folder / "evaluation.json", result)
    return result


async def run(choice, plan, demos):
    start = time.monotonic()
    await rl.requirement_checks(0, check_training=True)
    service = tinker.ServiceClient(display_name="RORgamma SFT dose to restore spontaneous thinking")
    success = False
    try:
        status("restoring-sft-weights")
        trainer = await rl.wait(service.create_training_client_from_state(plan["checkpoint"]))
        info = trainer.get_info().model_dump(mode="json")
        assert info["model_data"]["model_name"] == rl.FREE_MODEL and info["lora_rank"] == sft.RANK
        rl.save(OUT / "provider-info.json", info)
        baseline = await measure(trainer, choice, plan, 0)
        results = [baseline]
        previous = 0
        for dose in DOSES:
            if results[-1]["qualified"] >= MIN_SUCCESSES:
                break
            folder = OUT / f"dose-{dose:02d}"
            batch = demos[previous:dose]
            data = [datum(choice.ids, row["completion"]) for row in batch]
            tokens = sum(len(row["completion"]) for row in batch)
            status("training", demonstrations=dose, batch=len(batch))
            step_started = time.monotonic()
            response = await rl.wait(trainer.forward_backward(data, loss_fn="cross_entropy"))
            loss = response.metrics["loss:sum"]/tokens
            if not math.isfinite(loss):
                raise RuntimeError("Nonfinite thinking-trace loss")
            opt = await rl.wait(trainer.optim_step(tinker.AdamParams(
                learning_rate=LR, beta1=sft.C["adam_beta1"], beta2=sft.C["adam_beta2"], eps=sft.C["adam_eps"],
                weight_decay=sft.C["weight_decay"], grad_clip_norm=sft.C["grad_clip_norm"],
            )))
            norm = opt.metrics["unclipped_grad_l2:mean"]
            if not math.isfinite(norm) or norm <= 0:
                raise RuntimeError("Invalid supervised gradient")
            rl.save(folder / "training.json", dict(dose=dose, added_seeds=[row["seed"] for row in batch],
                average_loss=loss, gradient_norm=norm, supervised_tokens=tokens, seconds=time.monotonic()-step_started))
            results.append(await measure(trainer, choice, plan, dose))
            previous = dose
        selected = results[-1]["demonstrations"] if results[-1]["qualified"] >= MIN_SUCCESSES else None
        report = dict(plan=plan, doses=results, smallest_passing_dose=selected, optimizer_updates=len(results)-1,
                      elapsed_seconds=time.monotonic()-start)
        rl.save(OUT / "report.json", report)
        if previous:
            status("saving-final-trained-state", demonstrations=previous)
            try:
                await rl.requirement_checks(1)
                state = await rl.wait(trainer.save_state(f"thinking-restored-{previous:02d}-traces", ttl_seconds=rl.TTL))
                report["final_state"] = state.path
            except (RuntimeError, TimeoutError, tinker.APIError) as error:
                report["checkpoint_save_error"] = str(error)
            rl.save(OUT / "report.json", report)
        status("complete", smallest_passing_dose=selected)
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
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (OUT / "report.json").exists():
            return
        choice, plan, demos = prepare()
        path = OUT / "preflight.json"
        if args.run:
            if rl.read(path) != plan:
                raise RuntimeError("Offline preflight changed before launch")
            try:
                asyncio.run(run(choice, plan, demos))
            except Exception as error:
                status("interrupted", reason=str(error), error_type=type(error).__name__)
                raise
        else:
            for example in demos:
                datum(choice.ids, example["completion"])
            rl.save(path, plan)
            print("Audited native thinking targets and disjoint training and evaluation seeds.",
                  plan["eligible_demonstrations"], "distinct qualifying traces available.")


if __name__ == "__main__":
    main()
