"""Compare the saved state with fresh Adam and an equivalent first-pass loss."""
import argparse
import asyncio
import fcntl
import importlib.util
import math
from pathlib import Path
import time


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "controls"
spec = importlib.util.spec_from_file_location("training_probe", ROOT / "run.py")
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)
coin = probe.coin
tinker = coin.tinker


def signed_ce_data(records, loss_divisor):
    examples = probe.make_score_data(records)
    return [
        tinker.Datum(
            model_input=example.model_input,
            loss_fn_inputs=dict(
                target_tokens=example.loss_fn_inputs["target_tokens"],
                weights=[0.] * (len(record["input_ids"]) - 1) + [credit / loss_divisor],
            ),
        )
        for example, (record, credit) in zip(examples, records, strict=True)
    ]


async def control(name, method, fresh, rate, candidate, records, checkpoint):
    folder = OUT / name
    folder.mkdir(exist_ok=True)
    if (folder / "result.json").exists():
        return coin.read(folder / "result.json")
    config = coin.read(probe.MATCHED / "results/settings.json")
    config["learning_rate"] = rate
    meter = coin.Meter(folder / "usage.json", 1)
    coin.save(folder / "settings.json", dict(config, method=method, fresh_adam=fresh))
    probe.status("control-restoring", name)
    await coin.require_training_slot()
    caps = await meter.wait(tinker.RestClient().get_server_capabilities())
    if coin.FREE_MODEL not in str(caps):
        raise RuntimeError("Free Inkling route unavailable")
    service = tinker.ServiceClient(display_name=f"Fixed coin {name}")
    ok = False
    try:
        loader = service.create_training_client_from_state if fresh else service.create_training_client_from_state_with_optimizer
        client = await meter.wait(loader(checkpoint))
        info = client.get_info().model_dump(mode="json")
        coin.save(folder / "model.json", dict(info, training_run_id=client.model_id))
        if info["model_data"]["model_name"] != coin.FREE_MODEL or info["lora_rank"] != coin.C["rank"]:
            raise RuntimeError("Unexpected training model or adapter rank")
        data = probe.make_score_data(records)
        probe.status("control-scoring-before", name)
        before = await probe.train_score(client, data, records, meter)
        coin.save(folder / "before.json", before)
        baseline = coin.read(probe.isolation.CONTROL / "results/report.json")["mean_log_odds_heads"]["initial"]
        if abs(before["log_odds"] - baseline) > 0.01:
            raise RuntimeError("Control failed starting-policy verification")
        probe.status("control-backward", name)
        if method == "ppo":
            response = await meter.wait(client.forward_backward(
                [probe.native.make_datum(record, advantage, config["loss_divisor"]) for record, advantage in records],
                "ppo", probe.native.CLIPPING,
            ))
        else:
            response = await meter.wait(client.forward_backward(
                signed_ce_data(records, config["loss_divisor"]), "cross_entropy",
            ))
        audits = probe.native.audit_result(records, response)
        coin.save(folder / "backward.json", dict(metrics=response.metrics, audits=audits))
        probe.status("control-scoring-after-backward-before-optimizer", name)
        after_backward = await probe.train_score(client, data, records, meter)
        coin.save(folder / "after-backward.json", after_backward)
        probe.status("control-optimizer-step", name)
        opt = await meter.wait(client.optim_step(tinker.AdamParams(
            learning_rate=rate, beta1=config["adam_beta1"], beta2=config["adam_beta2"],
            eps=config["adam_eps"], weight_decay=config["weight_decay"], grad_clip_norm=config["grad_clip_norm"],
        )))
        norm = opt.metrics["unclipped_grad_l2:mean"]
        if not math.isfinite(norm) or norm <= 0:
            raise RuntimeError("Control returned an invalid gradient norm")
        coin.save(folder / "optimizer.json", opt.model_dump(mode="json"))
        probe.status("control-scoring-after", name)
        after = await probe.train_score(client, data, records, meter)
        coin.save(folder / "after.json", after)
        result = dict(method=method, fresh_adam=fresh, learning_rate=rate, grad_l2=norm,
                      heads_before=before["heads"], heads_after=after["heads"],
                      heads_after_backward=after_backward["heads"],
                      backward_log_odds_change=after_backward["log_odds"] - before["log_odds"],
                      log_odds_change=after["log_odds"] - before["log_odds"])
        if rate == 0. and abs(result["log_odds_change"]) > 0.01:
            probe.status("confirming-unexpected-zero-step-with-sampler", name)
            usage = await meter.wait(tinker.AdminClient().get_current_checkpoint_storage_usage())
            if (usage.effective_rate_usd_per_gigabyte_month == 0
                    and sum(item.checkpoint_count for item in usage.data) < 95
                    and sum(item.size_bytes for item in usage.data) < 97_000_000_000):
                snapshot = await meter.wait(client.save_weights_for_sampler("zero-lr-confirmation"))
                coin.save(folder / "sampler.json", dict(path=snapshot.path))
                sampler = await meter.wait(service.create_sampling_client(model_path=snapshot.path))
                result["sampler_confirmation"] = await coin.score(
                    sampler, meter, candidate["prompt_ids"], candidate["token_ids"],
                )
        coin.save(folder / "result.json", result)
        ok = True
    finally:
        try:
            await asyncio.wait_for(service.close("success" if ok else "errored"), timeout=30)
        except TimeoutError:
            coin.save(folder / "close-timeout.json", dict(completed=ok, at=time.time()))
            if not ok:
                raise
    return result


async def run(rate):
    OUT.mkdir(exist_ok=True)
    with (probe.OUT / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        candidate, records = probe.inputs()
        checkpoint = coin.read(coin.REFERENCE / "private/shared-initial.json")["state"]
        trials = {}
        controls = (
            ("zero_lr_ppo", "ppo", False, 0.),
            ("fresh_adam_ppo", "ppo", True, rate),
            ("restored_adam_signed_ce", "signed_ce", False, rate),
        )
        for name, method, fresh, step_size in controls:
            trials[name] = await control(name, method, fresh, step_size, candidate, records, checkpoint)
        coin.save(OUT / "report.json", dict(trials=trials, source=coin.digest(Path(__file__))))
        probe.status("controls-complete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--learning-rate", type=float, default=3e-7)
    args = parser.parse_args()
    if args.run:
        try:
            asyncio.run(run(args.learning_rate))
        except BaseException as exc:
            coin.save(OUT / "interruption.json", dict(error=type(exc).__name__, reason=str(exc), at=time.time()))
            raise
    else:
        _, rows = probe.inputs()
        loss_divisor = coin.read(probe.MATCHED / "results/settings.json")["loss_divisor"]
        data = signed_ce_data(rows, loss_divisor)
        for datum, (record, credit) in zip(data, rows, strict=True):
            ppo = probe.native.make_datum(record, credit, loss_divisor)
            assert datum.model_input.to_ints() == ppo.model_input.to_ints()
            assert datum.loss_fn_inputs["target_tokens"].to_torch().equal(ppo.loss_fn_inputs["target_tokens"].to_torch())
            assert datum.loss_fn_inputs["weights"].to_torch().equal(ppo.loss_fn_inputs["advantages"].to_torch())
        print("Signed cross-entropy weights exactly match the saved on-policy PPO token advantages.")
