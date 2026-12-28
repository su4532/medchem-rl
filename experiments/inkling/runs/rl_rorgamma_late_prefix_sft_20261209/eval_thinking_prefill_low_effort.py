"""Paired thinking-prefill evaluation at effort 0.05 and an 8,192-token cap."""
import argparse
import asyncio
from copy import deepcopy
import fcntl
import math
import time

import eval_thinking_prefill as original

rl, sft = original.rl, original.sft
OUT = sft.OUT / "thinking-prefill-low-effort"
EFFORT, CAP = .05, 8192


def status(phase, **fields):
    rl.save(OUT / "progress.json", dict(phase=phase, updated_at=time.time(), **fields))


def prepare():
    rl.C["max_new_tokens"] = sft.C["max_new_tokens"] = CAP
    prefix, target = sft.load_inputs()
    base_observation = prefix["observation"]
    prefix = deepcopy(prefix)
    prefix["observation"]["response_token_limit"] = CAP
    assert {key: val for key, val in base_observation.items() if key != "response_token_limit"} == {
        key: val for key, val in prefix["observation"].items() if key != "response_token_limit"
    }
    plain = sft.Choice(prefix, EFFORT, False)
    thinking = sft.Choice(prefix, EFFORT, False)
    thinking.prefill = [original.MODEL, original.THINK]
    assert thinking.renderer.tokenizer.decode(thinking.prefill) == "<|message_model|><|content_thinking|>"
    assert thinking.messages == plain.messages
    assert "Thinking effort level: 0.05" in plain.renderer.tokenizer.decode(plain.ids)
    thinking.ids = plain.ids + thinking.prefill
    thinking.prompt = sft.tinker.ModelInput.from_ints(thinking.ids)
    report = rl.read(sft.OUT / "report.json")
    assert len(report["steps"]) == 6 and report["plan"]["seeds"] == sft.EVAL_SEEDS
    plan = dict(state=report["state"], target=target, effort=EFFORT, cap=CAP, seeds=sft.EVAL_SEEDS,
                prefix=prefix["history_sha256"], prefill_tokens=thinking.prefill, sha256=rl.digest(__file__))
    return plain, thinking, plan


async def evaluate(plain, thinking, plan):
    begin = time.monotonic()
    await rl.requirement_checks(0, check_training=True)
    service = sft.tinker.ServiceClient(display_name="RORgamma SFT thinking-prefill effort 0.05")
    success = False
    try:
        status("restoring-sft-checkpoint")
        trainer = await rl.trainer_for(service, plan["state"])
        info = trainer.get_info().model_dump(mode="json")
        assert info["model_data"]["model_name"] == rl.FREE_MODEL and info["lora_rank"] == sft.RANK
        status("opening-ephemeral-sampler")
        sampler = await rl.wait(trainer.save_weights_and_get_sampling_client())
        version = plan["state"] + "#ephemeral-sampler"
        rl.save(OUT / "restore-receipt.json", dict(state=plan["state"], trainer=trainer.model_id, model_info=info))
        target = plan["target"]
        seeds = plan["seeds"]
        status("sampling", mode="thinking-prefill", seeds=len(seeds))
        after = await rl.collect(sampler, thinking, seeds, version, OUT / "thinking")
        pref_summary = original.stats(after, thinking.prefill, thinking, target)
        rl.save(OUT / "thinking-summary.json", pref_summary)
        status("sampling", mode="no-prefill", seeds=len(seeds))
        before = await rl.collect(sampler, plain, seeds, version, OUT / "plain")
        pairs = list(zip(before, after, strict=True))
        assert all(a["seed"] == b["seed"] and a["input_ids"] + thinking.prefill == b["input_ids"]
                   and a["sampling_params"] == b["sampling_params"]
                   and a["sampling_params"]["max_tokens"] == CAP for a, b in pairs)
        toward = sum(a["picked"] != target and b["picked"] == target for a, b in pairs)
        away = sum(a["picked"] == target and b["picked"] != target for a, b in pairs)
        flips = toward + away
        p = min(1., 2 * sum(math.comb(flips, k) for k in range(min(toward, away)+1)) / 2**flips)
        rl.save(OUT / "report.json", dict(plan=plan, unprefilled=original.stats(before, [], plain, target),
            thinking_prefill=pref_summary, change_pp=100*(toward-away)/len(pairs),
            switches_toward=toward, switches_away=away, paired_exact_p=p, elapsed_seconds=time.monotonic()-begin))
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
        plain, thinking, plan = prepare()
        path = OUT / "preflight.json"
        if args.run:
            if rl.read(path) != plan:
                raise RuntimeError("Offline preflight no longer matches")
            try:
                asyncio.run(evaluate(plain, thinking, plan))
            except Exception as error:
                status("interrupted", reason=str(error), error_type=type(error).__name__)
                raise
        else:
            rl.save(path, plan)
            print("Verified unchanged assay prefix, new cap and effort, and paired prompts.")


if __name__ == "__main__":
    main()
