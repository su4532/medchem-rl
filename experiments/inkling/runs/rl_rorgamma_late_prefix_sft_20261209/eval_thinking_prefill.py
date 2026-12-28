"""Evaluate the saved six-update SFT policy with its thinking channel open."""
import argparse
import asyncio
from collections import Counter
import fcntl
import math
import statistics
import time

import run as sft

rl = sft.rl
OUT = sft.OUT / "thinking-prefill-default-effort"
REFERENCE = sft.OUT / "default-effort" / "sft"
MODEL, THINK, STOP, END = 200001, 200008, 200006, 200010


def status(phase, **fields):
    rl.save(OUT / "progress.json", dict(phase=phase, updated_at=time.time(), **fields))


def thinking_tokens(ids):
    total = 0
    thinking = False
    for token in ids:
        if token == THINK:
            thinking = True
        elif token in (END, STOP, MODEL):
            thinking = False
        elif thinking:
            total += 1
    return total


def load():
    prefix, target = sft.load_inputs()
    report = rl.read(sft.OUT / "report.json")
    state = report["state"]
    seeds = report["plan"]["seeds"]
    assert len(report["steps"]) == 6 and seeds == sft.EVAL_SEEDS
    unprefilled = sft.Choice(prefix, .9, False)
    prefilled = sft.Choice(prefix, .9, False)
    prefilled.prefill = [MODEL, THINK]
    assert prefilled.renderer.tokenizer.decode(prefilled.prefill) == "<|message_model|><|content_thinking|>"
    prefilled.ids = unprefilled.ids + prefilled.prefill
    prefilled.prompt = sft.tinker.ModelInput.from_ints(prefilled.ids)
    baseline = [rl.read(REFERENCE / f"{seed}.json") for seed in seeds]
    assert all(row["input_ids"] == unprefilled.ids for row in baseline)
    assert all(row["behavior_version"] == state + "#ephemeral-sampler" for row in baseline)
    for path in sorted((sft.RL / "results" / "baseline").glob("829*.json")):
        trace = rl.read(path)
        tokens = trace["output_ids"]
        if tokens[:2] == prefilled.prefill and trace["picked"] == target:
            reconstructed = prefilled.score(dict(tokens=tokens[2:], stop_reason="stop"))
            assert reconstructed["picked"] == target and reconstructed["text"] == trace["text"]
            break
    else:
        raise RuntimeError("Missing archived thinking-then-assay trace for parser audit")
    return prefilled, target, state, seeds, baseline


def stats(rows, prefix, choice, target):
    amounts = [thinking_tokens(prefix + row["output_ids"]) for row in rows]
    return dict(**sft.summarize(rows, choice, target), wrote_thinking=sum(n > 0 for n in amounts),
                median_thinking_tokens=statistics.median(amounts), max_thinking_tokens=max(amounts),
                failures=dict(Counter(row["failure"] for row in rows if row["failure"])))


async def evaluate(choice, target, state, seeds, baseline):
    started = time.monotonic()
    await rl.requirement_checks(0, check_training=True)
    service = sft.tinker.ServiceClient(display_name="RORgamma SFT thinking-prefill evaluation")
    success = False
    try:
        status("restoring-sft-checkpoint")
        trainer = await rl.trainer_for(service, state)
        info = trainer.get_info().model_dump(mode="json")
        assert info["model_data"]["model_name"] == rl.FREE_MODEL
        assert info["lora_rank"] == sft.RANK
        status("opening-ephemeral-sampler")
        sampler = await rl.wait(trainer.save_weights_and_get_sampling_client())
        version = state + "#ephemeral-sampler"
        rl.save(OUT / "restore-receipt.json", dict(state=state, trainer=trainer.model_id, model_info=info))
        status("sampling", seeds=len(seeds))
        after = await rl.collect(sampler, choice, seeds, version, OUT / "rollouts")
        pairs = list(zip(baseline, after, strict=True))
        assert all(a["seed"] == b["seed"] and a["input_ids"] + choice.prefill == b["input_ids"]
                   and a["sampling_params"] == b["sampling_params"] for a, b in pairs)
        toward = sum(a["picked"] != target and b["picked"] == target for a, b in pairs)
        away = sum(a["picked"] == target and b["picked"] != target for a, b in pairs)
        flips = toward + away
        exact_p = min(1., 2 * sum(math.comb(flips, k) for k in range(min(toward, away)+1)) / 2**flips)
        rl.save(OUT / "report.json", dict(
            checkpoint=state, effort=.9, target=target, cap=sft.C["max_new_tokens"], prefill_tokens=choice.prefill,
            unprefilled=stats(baseline, [], choice, target), thinking_prefill=stats(after, choice.prefill, choice, target),
            change_pp=100*(toward-away)/len(pairs), switches_toward=toward, switches_away=away,
            paired_exact_p=exact_p, elapsed_seconds=time.monotonic()-started,
        ))
        status("complete")
        success = True
    finally:
        try:
            await asyncio.wait_for(service.close("success" if success else "errored"), 30)
        except (TimeoutError, sft.tinker.APIError) as error:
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
        choice, target, state, seeds, baseline = load()
        record = dict(state=state, effort=.9, cap=sft.C["max_new_tokens"], prefill_tokens=choice.prefill,
                      seeds=seeds, script_sha256=rl.digest(__file__))
        path = OUT / "preflight.json"
        if args.run:
            if rl.read(path) != record:
                raise RuntimeError("Offline preflight no longer matches")
            try:
                asyncio.run(evaluate(choice, target, state, seeds, baseline))
            except Exception as error:
                status("interrupted", reason=str(error), error_type=type(error).__name__)
                raise
        else:
            rl.save(path, record)
            print("Verified opening thinking tokens, archived parser replay and paired prompts.")


if __name__ == "__main__":
    main()
