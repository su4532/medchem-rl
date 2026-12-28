"""Continue saved rollouts past short, valid thinking blocks."""
import asyncio
import fcntl
import time

import route_assay_number as numbered

prior, route, rl, tinker = numbered.prior, numbered.route, numbered.rl, numbered.tinker
audit, sequential = numbered.audit, numbered.sequential
SOURCE = numbered.OUT
OUT = SOURCE / "untruncated"


def record_for(sample, step, attempt):
    thought = [m.get("reasoning_content") or "" for m in (sample.get("parsed_messages") or [])
               if m.get("role") == "assistant"]
    native = sample["output_ids"][:2] == [audit.MODEL, audit.THINK]
    return dict(assay=step, attempt=attempt, compound=sample["picked"], failure=sample["failure"],
                native_thinking=native, thinking_tokens=audit.thinking_tokens(sample["output_ids"]),
                has_reasoning_text=native and any(s.strip() for s in thought), seed=sample["seed"])


async def rollout(sampler, version, row, graph, plan, seed, folder, indexed, source=None):
    episode = rl.Episode(row, graph)
    optimal = set(plan["actions"])
    records, selected = [], []
    terminal = None
    for step in range(1, len(optimal)+1):
        feedback = []
        for attempt in range(3):
            observation = route.observation(episode)
            if feedback:
                observation["correction_feedback"] = feedback
            choice = numbered.choice_for(observation, plan["elites"], indexed)
            old = source/f"assay-{step:02d}"/f"{seed+step}.json" if source and attempt == 0 else None
            if old is not None and old.exists():
                sample = rl.read(old)
                expected = dict(seed=seed+step, temperature=rl.C["temperature"], max_tokens=route.CAP)
                assert sample["input_ids"] == choice.ids
                assert all(sample["sampling_params"][k] == v for k,v in expected.items())
                rl.save(folder/f"assay-{step:02d}"/"reused.json", dict(source=str(old), sha256=rl.digest(old)))
            else:
                sample, = await rl.collect(sampler, choice, [seed+step+attempt*1000], version,
                                           folder/f"assay-{step:02d}"/f"attempt-{attempt+1}")
            turn = record_for(sample, step, attempt+1)
            records.append(turn)
            if sample["failure"] == "output_limit":
                terminal = "output_limit"
                break
            if sample["picked"] is not None:
                if sample["picked"] not in optimal:
                    terminal = "off_route"
                    break
                episode.step(rl.parse(sample["text"]))
                selected.append(turn)
                break
            feedback.append(dict(error=sample["failure"], remaining_corrections=2-attempt))
            if attempt == 2:
                terminal = "protocol_failure"
        rl.save(folder/"progress.json", dict(on_route=len(selected), assay=step, terminal=terminal))
        if terminal:
            break
    result = dict(seed=seed, indexed=indexed, on_route=len(selected), score=episode.score(), records=records,
                  measured=selected, terminal=terminal or "optimal_assay_count", temperature=rl.C["temperature"],
                  valid_reasoning_turns=sum(x["has_reasoning_text"] for x in selected))
    rl.save(folder/"summary.json", result)
    return result


async def run(row, graph, plan, report):
    started = time.monotonic()
    route.OUT = OUT
    await rl.requirement_checks(0, check_training=True)
    service = tinker.ServiceClient(display_name="RORgamma continuing saved unprefilled evaluations")
    success = False
    try:
        route.status("restoring-evaluation-weights")
        checkpoint = report["checkpoint"]
        trainer = await rl.wait(service.create_training_client_from_state(checkpoint))
        assert trainer.get_info().model_data.model_name == rl.FREE_MODEL
        sampler, version = await sequential.publish(trainer, 22, report["checked"][-1]["update"])
        route.status("following-the-original-evaluation-seeds")

        def repeat(name, variant):
            seed = report[variant]["seed"]
            src = SOURCE/"rollouts"/name/str(seed)
            return rollout(sampler, version, row, graph, plan, seed, OUT/name, report[variant]["indexed"], src)

        number, original = await asyncio.gather(repeat("numbered", "numbered"), repeat("original", "original"))
        temperature = rl.C["temperature"]
        try:
            rl.C["temperature"] = 0.2
            cooler = await repeat("numbered-cooler", "numbered_cooler")
        finally:
            rl.C["temperature"] = temperature
        rl.save(OUT/"report.json", dict(checkpoint=checkpoint, numbered=number, original=original,
                numbered_cooler=cooler, seconds=time.monotonic()-started))
        route.status("complete")
        success = True
    finally:
        await asyncio.wait_for(service.close("success" if success else "errored"), 30)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with (OUT/"run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not (OUT/"report.json").exists():
            row, graph, plan, *_ = prior.prepare()
            route.OUT = OUT
            report = rl.read(SOURCE/"report.json")
            try:
                asyncio.run(run(row, graph, plan, report))
            except Exception as error:
                route.status("interrupted", error_type=type(error).__name__, reason=str(error))
                raise
