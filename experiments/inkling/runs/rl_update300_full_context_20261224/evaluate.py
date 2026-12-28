"""Separate 64-rollout evaluation of the preserved PPO update-300 checkpoint."""
import argparse
import asyncio
import copy
import fcntl
import json
from pathlib import Path
import sys
import time

import tinker

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "rl_multitarget20_ppo400_20261223"
OLD = SOURCE / "results"
OUT = ROOT / "results"
STAGE = "update-300-full-context"
RUN = OUT / "evaluation" / STAGE
sys.path.insert(0, str(SOURCE))
import multienv_train as original
from multienv_train import provider, read, save, digest

render_original = provider.render
FREE = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
MAX_CONTEXT = 65536


def pin(path, data):
    if path.exists():
        if read(path) != data:
            raise RuntimeError(f"Resume mismatch at {path}")
    else:
        save(path, data)


def render_full(renderer, obs, config):
    """Set the model-visible limit and the request budget from the final prompt."""
    if config["max_sequence_tokens"] != MAX_CONTEXT:
        raise ValueError("Unexpected context window")
    # Including the numeric allowance in the message can change the prompt length.
    # Re-render until the allowance agrees with the tokenizer.
    obs["response_token_limit"] = MAX_CONTEXT
    for _ in range(6):
        result = render_original(renderer, obs, dict(config, max_new_tokens=0))
        available = MAX_CONTEXT - len(result[1].to_ints())
        if available <= 0:
            raise RuntimeError("No context space for generation")
        if available == obs["response_token_limit"]:
            config["max_new_tokens"] = available
            return result
        obs["response_token_limit"] = available
    raise RuntimeError("Model-visible output budget did not converge")


class EvaluationBackend(provider.Backend):
    """Each lane gets its own config. Reuse the frozen episode and replay code."""
    async def episode(self, client, folder, seed, version, row, data):
        lane = copy.copy(self)
        lane.config = dict(self.config)
        return await provider.Backend.episode(lane, client, folder, seed, version, row, data)


def prepare():
    # All writes, including the frozen renderer verification, are in this experiment.
    original.OUT = OUT / "reference"
    reference, cases, panel = original.prepare()
    assert read(original.OUT / "runtime-plan.json") == read(OLD / "runtime-plan.json")
    original.OUT = OUT
    engine = original.parent.engine
    engine.ROOT, engine.OUT = ROOT, OUT
    cfg = dict(reference.config, display_name=STAGE)
    assert cfg["model"] == FREE and cfg["rank"] == 8 and cfg["effort"] == .05
    assert cfg["max_new_tokens"] == 16384 and cfg["max_sequence_tokens"] == MAX_CONTEXT
    backend = EvaluationBackend(cfg, engine.Meter(cfg))
    selection = read(OLD / "selection.json")
    labels = selection["heldout_targets"]
    assert labels == panel["heldout"] and len(labels) == len(set(labels)) == 8
    assert panel["heldout_eval_replicates"] == cfg["group_size"] == 8
    state = read(OLD / "resume.json")["milestones"]["300"]
    assert state.endswith("/weights/multitarget20-update-300")
    base = read(OLD / "evaluation/base/summary.json")
    checks = {}
    for target in labels:
        first = panel["seed_domains"]["evaluation"] + list(panel["cases"]).index(target)*32
        seeds = list(range(first, first+8))
        assert seeds == [s["seed"] for s in base["targets"][target]["episodes"]]
        prior = OLD / "evaluation/update-300" / target / "summary.json"
        if prior.exists():
            prior_data = read(prior)
            assert prior_data["policy"] == state
            assert seeds == [s["seed"] for s in prior_data["episodes"]]
        ep = provider.Episode(*cases[target])
        obs = original.observe(ep, (), cfg["contract"])
        frozen = read(OLD / "initial-prompts" / f"{target}.json")
        new_obs = copy.deepcopy(obs)
        local = cfg.copy()
        messages, prompt, _ = render_full(backend.renderer, new_obs, local)
        assert new_obs == dict(obs, response_token_limit=local["max_new_tokens"])
        assert messages[0] == frozen["messages"][0]
        assert json.loads(messages[1]["content"]) == dict(
            json.loads(frozen["messages"][1]["content"]), response_token_limit=local["max_new_tokens"])
        assert len(prompt.to_ints()) + local["max_new_tokens"] == MAX_CONTEXT
        assert local["max_new_tokens"] > 16384
        initial = OUT / "initial-prompts" / f"{target}.json"
        pin(initial, dict(messages=messages, token_ids=prompt.to_ints()))
        checks[target] = dict(seeds=seeds, initial_tokens=len(prompt.to_ints()),
                              initial_allowance=local["max_new_tokens"],
                              prompt_sha256=digest(initial), total_budget=ep.row["total_budget"])
    assert len(set(s for c in checks.values() for s in c["seeds"])) == 64
    pin(OUT / "plan.json", dict(source=SOURCE.name, source_hash=digest(SOURCE/"panel-plan.json"),
        script_hash=digest(Path(__file__)), state=state, model=FREE, strategy="65536 minus rendered input",
        effort=cfg["effort"], temperature=cfg["temperature"], top_p=cfg["top_p"], top_k=cfg["top_k"],
        assay_percent=20, targets=checks, runtime=read(OLD/"runtime-plan.json")["runtime"]))
    # Process-local hook. No files or objects in the active trainer are changed.
    provider.render = render_full
    return backend, cases, panel, selection, state, base


def make_report(summary, base, labels):
    prior = OLD / "evaluation/update-300/summary.json"
    stats = {}
    for label in labels:
        episodes = summary["targets"][label]["episodes"]
        assert len(episodes) == 8
        stats[label] = dict(
            mean_recall=summary["targets"][label]["mean_recall_percent"],
            elite_counts=[e["elite_recovered"] for e in episodes],
            elites=episodes[0]["elite_count"], budget=episodes[0]["total_budget"],
            total_tokens=sum(e["output_tokens"] for e in episodes),
            cutoffs=sum(e["termination"] == "output_limit" for e in episodes),
            completed=sum(e["termination"] == "budget_exhausted" for e in episodes))
    result = dict(policy=summary["policy"], heldout_macro_recall=summary["heldout_macro_recall"],
                  per_target=stats, versus_base=original.compare(base, summary, labels),
                  original_capped_file=str(prior))
    if prior.exists():
        before = read(prior)
        assert before["policy"] == summary["policy"]
        result.update(versus_capped=original.compare(before, summary, labels),
                      capped_macro_recall=before["heldout_macro_recall"],
                      capped_cutoffs=sum(e["termination"] == "output_limit"
                         for k in labels for e in before["targets"][k]["episodes"]))
    save(OUT / "report.json", result)
    original.status("complete", stage=STAGE, heldout_macro_recall=summary["heldout_macro_recall"],
                    output_limits=sum(t["cutoffs"] for t in stats.values()))

async def run(backend, cases, panel, selection, state, base):
    summary_file = RUN / "summary.json"
    if not summary_file.exists():
        original.status("checking_checkpoint", stage=STAGE)
        wait = backend.meter.wait
        rest = tinker.RestClient()
        caps = (await wait(rest.get_server_capabilities())).model_dump(mode="json")
        if FREE not in str(caps):
            raise RuntimeError("Free model absent, refusing paid fallback")
        info = (await wait(rest.get_weights_info_by_tinker_path(state))).model_dump(mode="json")
        if info["base_model"] != FREE or not info["is_lora"] or info["lora_rank"] != 8:
            raise ValueError("Unexpected model or adapter")
        pin(OUT / "checkpoint-info.json", info)
        original.status("loading_frozen_weights", stage=STAGE)
        service = tinker.ServiceClient(display_name=STAGE)
        success = False
        try:
            # A training-state checkpoint needs a separate weights-only restore
            # before the ephemeral sampler can be made. No optimization or saves.
            restored = await wait(service.create_training_client_from_state(state))
            actual = restored.get_info().model_dump(mode="json")
            assert actual["model_data"]["model_name"] == FREE
            assert actual["is_lora"] and actual["lora_rank"] == 8
            assert not state.startswith("tinker://" + restored.model_id + "/")
            save(OUT / f"load-{time.time_ns()}.json",
                 dict(source=state, restored_model_id=restored.model_id, info=actual))
            original.status("opening_snapshot", stage=STAGE)
            sampler = backend.limit(await wait(restored.save_weights_and_get_sampling_client()))
            await original.evaluate(backend, sampler, cases, panel, selection, STAGE, state, False)
            success = True
        finally:
            await asyncio.wait_for(service.close("success" if success else "errored"), timeout=45)
    summary = read(summary_file)
    assert summary["policy"] == state
    make_report(summary, base, selection["heldout_targets"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true", help="Run after offline verification")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prepared = prepare()
        print("Verified original prompts, 8 targets, 64 paired seeds, and full-context allowances.",
              flush=True)
        if args.run:
            if (ROOT / "STOP").exists():
                return
            asyncio.run(run(*prepared))


if __name__ == "__main__":
    main()
