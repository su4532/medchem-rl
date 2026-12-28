"""One-assay RORγ control from a saved trajectory prefix."""
import argparse
import asyncio
from collections import Counter
import fcntl
import importlib.metadata
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent / "rl_overfit_rorgamma_singlehop28assays_20261208"
OUT = ROOT / "results"
sys.path.insert(0, str(PARENT / "source"))

from common import read
from credit import turn_advantages
from environment import Episode, INSTRUCTIONS, InvalidAction, digest, parse, save
from native import guarded_update, split_records
from provider import FREE_MODEL, final_text, render, sample_json
import tinker
from tml_renderers import renderers


C = dict(read(PARENT / "configuration.json"), display_name="RORgamma late prefix one assay",
         seed=8291201, target_updates=6, max_groups=12, operation_timeout_seconds=600,
         auxiliary_progress_weight=0., wall_hours=1.)
EVAL_SEEDS = list(range(829130000, 829130064))
CALIBRATION_SIZE = 12
MAX_PREFIXES = 4
PIPELINE_DEPTH = 4
TTL = 604800


def status(phase, **details):
    save(OUT / "progress.json", dict(phase=phase, updated_at=time.time(), **details))


async def wait(operation):
    return await asyncio.wait_for(operation, timeout=C["operation_timeout_seconds"])


def make_prefixes():
    row = read(PARENT / "private/row.json")
    data_path = PARENT / "private/environment.json"
    data = read(data_path)
    episode = Episode(row, data)
    exact = {episode.to_id[key]: node["measurement"]["p_activity"] for key, node in episode.nodes.items()
             if node["measurement"].get("relation", "=") == "="
             and node["measurement"]["p_activity"] is not None}
    elite_ids = sorted(key for key, value in exact.items() if value >= max(exact.values()) - math.log10(3) - 1e-10)
    assert len(elite_ids) == 16
    archive = PARENT / "results/evaluations/base-selection"
    candidates = []
    for sample in sorted(archive.glob("sample-*")):
        ep = Episode(row, data)
        for path in sorted(sample.glob("turn-*.json")):
            record = read(path)
            action = record.get("action")
            if not record["assay_committed"]:
                continue
            if 8 <= len(ep.history) <= 16 and action["compound_id"] in elite_ids:
                previous = record["observation"]
                for field in ("assay_history", "prior_decisions", "available_choices", "assay_context"):
                    assert ep.observation()[field] == previous[field], (path.name, field)
                obs = ep.observation()
                sentence = "You have one new assay remaining after the supplied measurement history."
                pre, _, post = INSTRUCTIONS.partition("The rollout score is the fraction")
                _, marker, tail = post.partition("Every decision shows the complete frontier")
                assert marker
                obs.update(task=pre + sentence + " " + marker + tail,
                           total_measurements_allowed=len(ep.measured) + 1, measurements_remaining=1,
                           response_token_limit=C["max_new_tokens"])
                obs["task"] = obs["task"].replace(
                    "Invalid answers do not spend measurements; two correction attempts are allowed per decision, then the episode ends.",
                    "An invalid answer ends this one-decision rollout without an assay.")
                ids = [o["compound_id"] for o in obs["available_choices"]]
                assert action["compound_id"] in ids and len(ids) > 1
                assert all(set(o) == {"compound_id", "smiles"} for o in obs["available_choices"])
                assert len(obs["prior_decisions"]) == len(ep.history)
                assert "assayed_protein" in obs["assay_context"]
                candidates.append(dict(source=str(path.relative_to(ROOT.parent)), source_sha256=digest(path),
                    graph_sha256=digest(data_path), history_sha256=digest_history(obs), observation=obs,
                    eligible_elites=sorted(set(ids).intersection(elite_ids))))
                break
            ep.step(action)
    distinct = {c["history_sha256"]: c for c in candidates}
    prefixes = sorted(distinct.values(),
                      key=lambda c: (c["observation"]["measurements_used"], c["source"]))[:MAX_PREFIXES]
    if not prefixes:
        raise RuntimeError("No verified late prefixes")
    return prefixes


def digest_history(obs):
    import hashlib
    return hashlib.sha256(str([x["compound_id"] for x in obs["assay_history"]]).encode()).hexdigest()


class Choice:
    def __init__(self, prefix):
        self.observation = prefix["observation"]
        self.legal = {o["compound_id"] for o in self.observation["available_choices"]}
        self.elite = set(prefix["eligible_elites"])
        self.renderer = renderers.Inkling2(effort=C["effort"])
        self.messages, self.prompt, self.parser = render(self.renderer, self.observation, C)
        self.ids = self.prompt.to_ints()

    def validate(self, action):
        if (set(action) != {"action", "compound_id", "rationale"} or action["action"] != "assay"
                or type(action["compound_id"]) is not int or action["compound_id"] not in self.legal):
            raise InvalidAction("Expected an assay from the full saved frontier")
        return action["compound_id"]

    def score(self, seq):
        if seq["stop_reason"] != "stop":
            return dict(picked=None, text="", failure="output_limit")
        try:
            text, messages = final_text(self.parser, seq["tokens"])
            picked = self.validate(parse(text))
        except (ValueError, TypeError, InvalidAction) as error:
            return dict(picked=None, text=locals().get("text", ""), failure=str(error))
        return dict(picked=picked, text=text, parsed_messages=messages, failure=None)


def offline_audit(prefixes):
    rows = []
    for prefix in prefixes:
        choice = Choice(prefix)
        target = min(choice.elite)
        action = dict(action="assay", compound_id=target, rationale="Test this available analog.")
        assert choice.validate(parse(tinker_json(action))) == target
        measured = choice.observation["assay_history"][0]["compound_id"]
        for invalid in (dict(action, compound_id=measured), dict(action, compound_id=True),
                        dict(action, action="stop"), dict(action, reward=1)):
            try:
                choice.validate(invalid)
            except InvalidAction:
                pass
            else:
                raise AssertionError("Invalid assay accepted")
        assert choice.score(dict(stop_reason="length"))["picked"] is None
        rows.append(dict(history=prefix["history_sha256"],
                         past_assays=choice.observation["measurements_used"] - 1,
                         legal_candidates=len(choice.legal), eligible_elites=len(choice.elite),
                         prompt_tokens=len(choice.ids)))
    return rows


def tinker_json(action):
    import json
    return json.dumps(action)


async def collect(sampler, choice, seeds, version, folder):
    limit = asyncio.Semaphore(12)
    save(folder / "prompt.json", dict(messages=choice.messages, input_ids=choice.ids))

    async def sample(seed):
        params = tinker.SamplingParams(max_tokens=C["max_new_tokens"], temperature=C["temperature"],
            top_p=C["top_p"], top_k=C["top_k"], stop=choice.renderer.stop(), seed=seed)
        path = folder / f"{seed}.json"
        request = dict(seed=seed, behavior_version=version, sampling_params=params.model_dump(mode="json"))
        if path.exists():
            row = read(path)
            if any(row[key] != value for key, value in request.items()) or row["input_ids"] != choice.ids:
                raise RuntimeError("Saved sample belongs to a different prompt or policy")
            return row
        save(folder / "requests" / path.name, request)
        async with limit:
            start = time.monotonic()
            reply = await wait(sampler.sample(prompt=choice.prompt, num_samples=1, sampling_params=params))
            seconds = time.monotonic() - start
        raw = sample_json(reply)
        seq, = raw["sequences"]
        output, logps = seq["tokens"], seq["logprobs"]
        if not output or logps is None or len(output) != len(logps) or not all(map(math.isfinite, logps)):
            raise RuntimeError("Missing or invalid on-policy sampling likelihoods")
        record = dict(**request, raw=raw, input_ids=choice.ids, output_ids=output, sampling_logps=logps,
                      **choice.score(seq), turn=0, assay_index=0, sampling_seconds=seconds)
        save(path, record)
        return record

    results = await asyncio.gather(*(sample(seed) for seed in seeds), return_exceptions=True)
    for result in results:
        if isinstance(result, BaseException):
            raise result
    return results


def counts(rows, choice, target):
    return dict(samples=len(rows), designated_hits=sum(row["picked"] == target for row in rows),
                any_elite_hits=sum(row["picked"] in choice.elite for row in rows),
                no_assay=sum(row["picked"] is None for row in rows),
                output_limit=sum(row["failure"] == "output_limit" for row in rows),
                completion_tokens=sum(len(row["output_ids"]) for row in rows))


async def requirement_checks(extra, check_training=False):
    usage = await wait(tinker.AdminClient().get_current_checkpoint_storage_usage())
    n = sum(x.checkpoint_count for x in usage.data)
    size = sum(x.size_bytes for x in usage.data)
    if usage.effective_rate_usd_per_gigabyte_month != 0 or n + extra >= 100 or size >= 95_000_000_000:
        raise RuntimeError("Insufficient free checkpoint capacity for this run")
    rest = tinker.RestClient()
    if check_training:
        caps = await wait(rest.get_server_capabilities())
        if FREE_MODEL not in str(caps):
            raise RuntimeError("Configured free route unavailable")
        search = tinker.types.SessionSearchRequest(owner=tinker.types.AccessibleSearchOwner(),
            statuses=[tinker.types.ActiveSessionStatusQuery()], limit=100)
        sessions = await wait(rest.search_sessions(search))
        if sessions.next_cursor is not None:
            raise RuntimeError("Unable to verify active trainers")
        for session in sessions.sessions:
            active = await wait(rest.get_session(session.session_id))
            if active.training_run_ids:
                raise RuntimeError("Another Tinker trainer is already active")
    return dict(checkpoints=n, bytes=size)


async def select_prefix(sampler, prefixes):
    for i, prefix in enumerate(prefixes):
        choice = Choice(prefix)
        status("calibrating", prefix=i + 1, samples=CALIBRATION_SIZE)
        start = time.monotonic()
        seeds = range(829120000 + 100*i, 829120000 + 100*i + CALIBRATION_SIZE)
        rows = await collect(sampler, choice, seeds, FREE_MODEL, OUT / "calibration" / f"prefix-{i+1}")
        options = Counter(r["picked"] for r in rows if r["picked"] in choice.elite)
        mixed = [option for option, hits in options.items() if 2 <= hits <= CALIBRATION_SIZE - 2]
        if mixed:
            target = min(mixed, key=lambda candidate: (abs(options[candidate] - 4), candidate))
            return dict(prefix=i, target=target, counts=counts(rows, choice, target),
                        calibration_seconds=time.monotonic()-start)
    raise RuntimeError("No calibrated prefix had a designated elite with mixed reward")


async def trainer_for(service, state=None):
    if state is not None:
        return await wait(service.create_training_client_from_state_with_optimizer(state))
    return await wait(service.create_lora_training_client(base_model=FREE_MODEL, rank=C["rank"], seed=C["seed"],
        train_mlp=C["train_mlp"], train_attn=C["train_attn"], train_unembed=C["train_unembed"]))


async def train(service, choice, target, resume, started):
    status("opening-trainer", restored_updates=resume["updates"])
    trainer = await trainer_for(service, resume["state"])
    info = trainer.get_info().model_dump(mode="json")
    if info["model_data"]["model_name"] != FREE_MODEL or info["lora_rank"] != C["rank"]:
        raise RuntimeError("Unexpected training model")
    run = OUT / "training" / trainer.model_id.replace(":", "-")
    save(run / "provider-info.json", info)
    initial_group = resume["groups"]
    updates = resume["updates"]
    attempts = list(resume["attempts"])
    while len(attempts) < C["max_groups"] and updates < C["target_updates"]:
        group = len(attempts) + 1
        if time.monotonic() - started > 3000:
            break
        if (ROOT / "STOP").exists():
            raise RuntimeError("Experiment stopped")
        if group == initial_group+1 or attempts[-1]["step"]:
            status("publishing-ephemeral-snapshot", group=group, updates=updates)
            sampler = await wait(trainer.save_weights_and_get_sampling_client())
            version = f"{trainer.model_id}/update-{updates}"
        seed_base = 829140000 + 100 * group
        folder = run / f"group-{group:02d}"
        status("training-rollouts", group=group, updates=updates)
        sample_start = time.monotonic()
        rows = await collect(sampler, choice, range(seed_base, seed_base+C["group_size"]), version, folder)
        sampling_seconds = time.monotonic()-sample_start
        rewards = [int(row["picked"] == target) for row in rows]
        rollouts = [[row] for row in rows]
        results = [dict(environment_id="rorgamma-late-prefix", immediate_rewards=[reward]) for reward in rewards]
        advantages, credit = turn_advantages(results, rollouts)
        save(folder / "credit.json", credit)
        step = len(set(rewards)) > 1
        backward_seconds, timing, optimizer_metrics = None, None, None
        if step:
            chunks = split_records(rollouts, advantages, C["backward_token_budget"], C["backward_max_records"])

            async def discard_gradients(_version):
                save(folder / "guard-failure.json", dict(optimizer_forbidden=True, recovery_state=resume["state"]))
                await service.close("errored")

            status("native-ppo-and-optimizer", group=group, updates=updates, chunks=len(chunks))
            before = time.monotonic()
            timing, optimizer = await guarded_update(trainer, chunks, C, version, discard_gradients,
                                                       pipeline_depth=PIPELINE_DEPTH, await_call=wait)
            backward_seconds = time.monotonic()-before
            optimizer_metrics = optimizer.model_dump(mode="json")
            updates += 1
        report = dict(group=group, updates=updates, step=step, sampling_seconds=sampling_seconds,
                      training_seconds=backward_seconds, **counts(rows, choice, target))
        save(folder / "metrics.json", dict(**report, native_ppo=timing, optimizer=optimizer_metrics))
        attempts.append(report)
        if step:
            status("saving-trainer", group=group, updates=updates)
            await requirement_checks(2)
            state = await wait(trainer.save_state(f"late-prefix-update-{updates:02d}", ttl_seconds=TTL))
            resume = dict(state=state.path, updates=updates, groups=group, attempts=attempts)
            save(OUT / "resume.json", resume)
    if updates == 0:
        raise RuntimeError("No mixed-reward updates in the bounded run")
    status("publishing-final-sampler", updates=updates)
    await requirement_checks(1)
    final = await wait(trainer.save_weights_for_sampler(f"late-prefix-final-{updates:02d}", ttl_seconds=TTL))
    receipt = dict(path=final.path, updates=updates, groups=len(attempts), attempts=attempts, state=resume["state"])
    save(OUT / "final-sampler.json", receipt)
    return receipt


async def live(prefixes, audited):
    started = time.monotonic()
    save(OUT / "configuration.json", dict(config=C, pipeline_depth=PIPELINE_DEPTH, eval_seeds=EVAL_SEEDS,
        runtime={key: importlib.metadata.version(key) for key in ("tinker", "tml-renderers", "torch")}))
    save(OUT / "private" / "verified-prefixes.json", prefixes)
    fit = OUT / "final-sampler.json"
    checkpoint = OUT / "resume.json"
    resume = read(checkpoint) if checkpoint.exists() else dict(state=None, updates=0, groups=0, attempts=[])
    capacity = await requirement_checks((C["target_updates"]-resume["updates"]+1) if not fit.exists() else 0,
                                        check_training=True)
    status("opening-free-sampling-session", storage=capacity)
    service = tinker.ServiceClient(display_name=C["display_name"])
    ok = False
    try:
        base = await wait(service.create_sampling_client(base_model=FREE_MODEL))
        selection = OUT / "private" / "selection.json"
        if selection.exists():
            selected = read(selection)
        else:
            selected = await select_prefix(base, prefixes)
            save(selection, selected)
        choice = Choice(prefixes[selected["prefix"]])
        target = selected["target"]
        assert target in choice.elite and choice.observation["measurements_remaining"] == 1
        status("baseline-evaluation", selected_prefix=audited[selected["prefix"]], calibration=selected["counts"],
               calibration_seconds=selected["calibration_seconds"], samples=len(EVAL_SEEDS))
        baseline_start = time.monotonic()
        before = await collect(base, choice, EVAL_SEEDS, FREE_MODEL, OUT / "baseline")
        save(OUT / "baseline-summary.json", dict(**counts(before, choice, target),
                                                wall_seconds=time.monotonic()-baseline_start))
        final = read(fit) if fit.exists() else await train(service, choice, target, resume, started)
        status("final-evaluation", updates=final["updates"], samples=len(EVAL_SEEDS))
        sampler = await wait(service.create_sampling_client(model_path=final["path"]))
        after = await collect(sampler, choice, EVAL_SEEDS, final["path"], OUT / "final")
        pairs = list(zip(before, after, strict=True))
        assert all(a["seed"] == b["seed"] and a["input_ids"] == b["input_ids"]
                   and a["sampling_params"] == b["sampling_params"] for a,b in pairs)
        toward = sum(a["picked"] != target and b["picked"] == target for a,b in pairs)
        away = sum(a["picked"] == target and b["picked"] != target for a,b in pairs)
        flips = toward + away
        paired_p = min(1., 2 * sum(math.comb(flips, k) for k in range(min(toward, away)+1)) / 2**flips)
        save(OUT / "report.json", dict(status="complete", prefix=audited[selected["prefix"]],
            target=target, baseline=counts(before, choice, target), trained=counts(after, choice, target),
            change_pp=100*(toward-away)/len(pairs), flips_toward=toward, flips_away=away, paired_exact_p=paired_p,
            updates=final["updates"], groups=final["groups"], attempts=final["attempts"], state=final["state"],
            sampler=final["path"], seconds=time.monotonic()-started, training_replicates=1))
        status("complete", updates=final["updates"])
        ok = True
    finally:
        try:
            await asyncio.wait_for(service.close("success" if ok else "errored"), 30)
        except (TimeoutError, tinker.APIError) as error:
            save(OUT / "session-close.json", dict(error=str(error)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Execute the bounded Tinker experiment")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    with (OUT / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (OUT / "report.json").exists():
            return
        prefixes = make_prefixes()
        audited = offline_audit(prefixes)
        receipt = dict(prefixes=audited, source_hash=digest(__file__),
                       original_source_hashes={n: digest(PARENT / "source" / f"{n}.py")
                          for n in ("native", "provider", "environment", "credit", "parent_environment")})
        preflight = OUT / "preflight.json"
        if args.run and read(preflight) != receipt:
            raise RuntimeError("Offline preflight no longer matches the launch")
        save(preflight, receipt)
        if args.run:
            try:
                asyncio.run(live(prefixes, audited))
            except Exception as error:
                status("interrupted", reason=str(error), error_type=type(error).__name__)
                raise
        else:
            print(receipt)


if __name__ == "__main__":
    main()
