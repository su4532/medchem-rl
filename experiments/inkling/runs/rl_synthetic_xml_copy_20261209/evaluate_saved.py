"""Evaluate the last available XML snapshot without creating another checkpoint."""
import asyncio
import fcntl
import math
from pathlib import Path
import time

from mixed_run import coin, runner


OUT = runner.OUT


def find_step_seven():
    studies = sorted((OUT / "training").glob("*/step-08/result.json"))
    if len(studies) != 1:
        raise RuntimeError("Expected one interrupted final update")
    attempt = studies[0].parent.parent
    model = coin.read(attempt / "model.json")["model_id"]
    plan = coin.read(OUT / "plan.json")
    before = coin.read(OUT / "resume.json")
    if before["step"] != 4 or plan["updates"] != 8:
        raise RuntimeError("Unexpected continuation boundary")
    rows = list((attempt / "step-08").glob("draw-*/*.json"))
    if not rows or any(coin.read(row)["behavior_version"] != f"{model}/snapshot-step-7" for row in rows):
        raise RuntimeError("Rollout version does not match the last published policy")
    return model, attempt, before, plan


async def run():
    with (OUT / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (OUT / "report.json").exists():
            return
        model, attempt, resume, plan = find_step_seven()
        if plan["held_out"] != runner.HELD_OUT or plan["source"] != coin.digest(Path(runner.__file__)):
            raise RuntimeError("Saved evaluation plan changed")
        meter = coin.Meter(OUT / "eval-usage.json", 1)
        rest = runner.tinker.RestClient()
        session_id = model.split(":train:", 1)[0]
        session = await meter.wait(rest.get_session(session_id))
        expected_sampler = f"{session_id}:sample:4"
        if len(session.sampler_ids) != 5 or expected_sampler not in session.sampler_ids:
            raise RuntimeError("The continuation's sampler publication count differs")
        meta = await meter.wait(rest.get_sampler(expected_sampler))
        if meta.base_model != coin.FREE_MODEL or not meta.model_path.startswith(f"tinker://{model}/sampler_weights/"):
            raise RuntimeError("Unexpected sampler provenance")
        version = meta.model_path
        coin.save(OUT / "eval-snapshot.json", dict(step=7, sampler=expected_sampler, path=version))
        initial = coin.read(coin.REFERENCE / "private/shared-initial.json")
        jobs = [(number, 862300000 + i) for i, number in enumerate(runner.HELD_OUT)]
        before = [coin.read(OUT / "baseline" / f"{seed}.json") for _, seed in jobs]
        if any(row["behavior_version"] != initial["sampler"] for row in before):
            raise RuntimeError("Baseline policy drift")
        backend = coin.NativeBackend(runner.CONFIG, meter)
        backend.service = runner.tinker.ServiceClient(display_name="Held-out evaluation of XML update 7")
        ok = False
        try:
            runner.status("evaluating-existing-snapshot", completed=7)
            sampler = await meter.wait(backend.service.create_sampling_client(model_path=version))
            after = await runner.collect(sampler, plan["mode"], jobs, version, OUT / "eval-step-07", meter)
            improved = sum(not a["clean_copy"] and b["clean_copy"] for a, b in zip(before, after, strict=True))
            regressed = sum(a["clean_copy"] and not b["clean_copy"] for a, b in zip(before, after, strict=True))
            flips = improved + regressed
            pvalue = min(1., 2 * sum(math.comb(flips, i) for i in range(min(improved, regressed)+1)) / 2**flips)
            history = resume["trajectory"] + [coin.read(attempt / f"step-{step:02d}" / "result.json") for step in range(5, 8)]
            coin.save(OUT / "report.json", dict(
                before=runner.summarize(before), after=runner.summarize(after), updates=7,
                last_optimizer_update=8, trajectory=history, mode=plan["mode"],
                paired=dict(improved=improved, regressed=regressed, two_sided_p=pvalue),
                checkpoint=version, eval_source=coin.digest(Path(__file__)), source=plan["source"],
            ))
            runner.status("complete", completed=7)
            ok = True
        finally:
            await coin.close_completed(backend, ok, OUT)


if __name__ == "__main__":
    try:
        asyncio.run(run())
    except BaseException as exc:
        coin.save(OUT / "evaluation-interruption.json", dict(error=type(exc).__name__, reason=str(exc), at=time.time()))
        raise
