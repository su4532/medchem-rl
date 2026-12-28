"""Hold updates fixed at two and repeat the first thinking-prefill example."""
import argparse
import asyncio
import fcntl
import math
import time

import restore_thinking as dose

rl, sft, tinker = dose.rl, dose.sft, dose.tinker
OUT = dose.OUT / "repeat-one-trace"


async def run(choice, plan, first, reference):
    begin = time.monotonic()
    await rl.requirement_checks(0, check_training=True)
    service = tinker.ServiceClient(display_name="RORgamma repeat one thinking trace")
    passed = False
    try:
        dose.status("restoring-sft-weights")
        trainer = await rl.wait(service.create_training_client_from_state(plan["checkpoint"]))
        info = trainer.get_info().model_dump(mode="json")
        assert info["model_data"]["model_name"] == rl.FREE_MODEL and info["lora_rank"] == sft.RANK
        rl.save(OUT / "provider-info.json", info)
        data = [dose.datum(choice.ids, first["completion"])]
        updates = []
        for step in range(1, 3):
            dose.status("training", distinct_traces=1, step=step)
            start = time.monotonic()
            response = await rl.wait(trainer.forward_backward(data, loss_fn="cross_entropy"))
            loss = response.metrics["loss:sum"] / len(first["completion"])
            if not math.isfinite(loss):
                raise RuntimeError("Nonfinite thinking-trace loss")
            optimizer = await rl.wait(trainer.optim_step(tinker.AdamParams(
                learning_rate=dose.LR, beta1=sft.C["adam_beta1"], beta2=sft.C["adam_beta2"],
                eps=sft.C["adam_eps"], weight_decay=sft.C["weight_decay"], grad_clip_norm=sft.C["grad_clip_norm"],
            )))
            norm = optimizer.metrics["unclipped_grad_l2:mean"]
            if not math.isfinite(norm) or norm <= 0:
                raise RuntimeError("Invalid supervised gradient")
            row = dict(step=step, trace_seed=first["seed"], average_loss=loss, gradient_norm=norm,
                       supervised_tokens=len(first["completion"]), seconds=time.monotonic()-start)
            updates.append(row)
            rl.save(OUT / f"update-{step}.json", row)
        result = await dose.measure(trainer, choice, plan, 1)
        report = dict(plan=plan, result=result, two_distinct=reference["doses"][-1],
                      updates=updates, elapsed_seconds=time.monotonic()-begin)
        rl.save(OUT / "report.json", report)
        if result["qualified"] >= dose.MIN_SUCCESSES:
            dose.status("saving-repeated-trace-checkpoint")
            try:
                await rl.requirement_checks(1)
                snapshot = await rl.wait(trainer.save_state("thinking-restored-one-trace-repeated", ttl_seconds=rl.TTL))
                report["final_state"] = snapshot.path
            except (RuntimeError, TimeoutError, tinker.APIError) as error:
                report["checkpoint_save_error"] = str(error)
            rl.save(OUT / "report.json", report)
        dose.status("complete", qualified=result["qualified"])
        passed = True
    finally:
        try:
            await asyncio.wait_for(service.close("success" if passed else "errored"), 30)
        except (TimeoutError, tinker.APIError) as error:
            rl.save(OUT / "session-close.json", dict(error=str(error)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    with (OUT / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (OUT / "report.json").exists():
            return
        parent = dose.OUT
        choice, source_plan, demos = dose.prepare()
        reference = rl.read(parent / "report.json")
        assert source_plan == reference["plan"] and reference["smallest_passing_dose"] == 2
        first = demos[0]
        original_first = rl.read(parent / "dose-01" / "training.json")
        assert original_first["added_seeds"] == [first["seed"]]
        dose.OUT = OUT
        plan = dict(checkpoint=source_plan["checkpoint"], target=source_plan["target"], effort=source_plan["effort"],
                    cap=source_plan["cap"], eval_seeds=source_plan["eval_seeds"], first_trace_seed=first["seed"],
                    first_trace_sha=first["source_sha256"], updates=2, learning_rate=dose.LR,
                    code_sha256=rl.digest(__file__))
        path = OUT / "preflight.json"
        if args.run:
            if rl.read(path) != plan:
                raise RuntimeError("Offline preflight changed before launch")
            try:
                asyncio.run(run(choice, plan, first, reference))
            except Exception as error:
                dose.status("interrupted", reason=str(error), error_type=type(error).__name__)
                raise
        else:
            dose.datum(choice.ids, first["completion"])
            rl.save(path, plan)
            print("Verified the first trace, original starting weights and matched evaluation seeds.")


if __name__ == "__main__":
    main()
