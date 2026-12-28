"""Measure the first fresh-Adam step directly in the exported adapter."""
import asyncio
import fcntl
import importlib.util
import math
from pathlib import Path
import shutil
import time
import urllib.request

import numpy as np
from safetensors import safe_open


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "weight_probe"
spec = importlib.util.spec_from_file_location("coin_controls", ROOT / "controls.py")
controls = importlib.util.module_from_spec(spec)
spec.loader.exec_module(controls)
probe = controls.probe
coin = probe.coin
tinker = controls.tinker


def download(url, destination):
    partial = destination.with_suffix(".partial")
    with urllib.request.urlopen(url, timeout=90) as source, partial.open("wb") as output:
        shutil.copyfileobj(source, output, length=4 * 1024 * 1024)
    partial.replace(destination)


async def export_adapter(client, name, meter):
    meter.check()
    usage = await meter.wait(tinker.AdminClient().get_current_checkpoint_storage_usage())
    if (usage.effective_rate_usd_per_gigabyte_month != 0
            or sum(item.checkpoint_count for item in usage.data) >= 93
            or sum(item.size_bytes for item in usage.data) >= 96_000_000_000):
        raise RuntimeError("Insufficient free Tinker storage for adapter export")
    snapshot = await meter.wait(client.save_weights_external(f"coin-adapter-{name}", ttl_seconds=7200))
    if not snapshot.path.startswith(f"tinker://{client.model_id}/external_weights/"):
        raise RuntimeError("Unexpected export owner")
    coin.save(OUT / f"{name}-path.json", dict(path=snapshot.path))
    urls = await meter.wait(tinker.RestClient().get_external_weights_urls(snapshot.path))
    target = OUT / f"{name}.safetensors"
    try:
        await asyncio.to_thread(download, urls.urls["adapter_model.safetensors"], target)
    except (OSError, KeyError) as exc:
        raise RuntimeError(f"Adapter download failed with {type(exc).__name__}") from None
    return target


def compare(before_path, after_path, learning_rate):
    norms = []
    counts = dict(parameters=0, changed=0, over_first_step_bound=0, initially_zero=0,
                  initially_zero_and_changed=0)
    maximum = 0.
    hot = []
    with safe_open(before_path, framework="np") as before, safe_open(after_path, framework="np") as after:
        if before.keys() != after.keys():
            raise RuntimeError("Adapter tensors have different names")
        for name in before.keys():
            original = before.get_tensor(name)
            updated = after.get_tensor(name)
            if original.shape != updated.shape or original.dtype != np.float32 or updated.dtype != np.float32:
                raise RuntimeError(f"Unexpected adapter shape or precision for {name}")
            if not np.isfinite(original).all() or not np.isfinite(updated).all():
                raise RuntimeError(f"Nonfinite adapter values for {name}")
            delta = np.abs(updated.astype(np.float64) - original)
            rounding = np.spacing(np.maximum(np.abs(original), np.abs(updated)))
            bound = 1.001 * learning_rate + 2 * rounding
            above = int(np.count_nonzero(delta > bound))
            maximum = max(maximum, float(delta.max()))
            norms.append(float(np.dot(delta.ravel(), delta.ravel())))
            counts["parameters"] += delta.size
            counts["changed"] += int(np.count_nonzero(delta))
            counts["over_first_step_bound"] += above
            counts["initially_zero"] += int(np.count_nonzero(original == 0))
            counts["initially_zero_and_changed"] += int(np.count_nonzero((original == 0) & (delta > 0)))
            if above:
                hot.append(dict(tensor=name, maximum=float(delta.max()), count=above))
    return dict(**counts, update_l2=math.sqrt(math.fsum(norms)), max_absolute_update=maximum,
                max_over_learning_rate=maximum / learning_rate,
                largest_exceedances=sorted(hot, key=lambda row: row["maximum"], reverse=True)[:10])


async def run():
    OUT.mkdir(exist_ok=True)
    with (probe.OUT / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (OUT / "report.json").exists():
            return
        _, records = probe.inputs()
        measured = coin.read(controls.OUT / "fresh_adam_ppo/result.json")
        checkpoint = coin.read(coin.REFERENCE / "private/shared-initial.json")["state"]
        settings = coin.read(probe.MATCHED / "results/settings.json")
        rate = measured["learning_rate"]
        meter = coin.Meter(OUT / "usage.json", 1)
        probe.status("weight-probe-restoring")
        await coin.require_training_slot()
        caps = await meter.wait(tinker.RestClient().get_server_capabilities())
        if coin.FREE_MODEL not in str(caps):
            raise RuntimeError("Free Inkling route unavailable")
        service = tinker.ServiceClient(display_name="Coin fresh Adam adapter step audit")
        ok = False
        try:
            client = await meter.wait(service.create_training_client_from_state(checkpoint))
            info = client.get_info().model_dump(mode="json")
            coin.save(OUT / "model.json", dict(info, training_run_id=client.model_id))
            if info["model_data"]["model_name"] != coin.FREE_MODEL or info["lora_rank"] != coin.C["rank"]:
                raise RuntimeError("Unexpected training model or adapter rank")
            data = probe.make_score_data(records)
            before = await probe.train_score(client, data, records, meter)
            coin.save(OUT / "before.json", before)
            if abs(before["heads"] - measured["heads_before"]) > 0.002:
                raise RuntimeError("Adapter probe did not reproduce starting policy")
            probe.status("weight-probe-exporting-before")
            before_path = await export_adapter(client, "before", meter)
            probe.status("weight-probe-one-step")
            response = await meter.wait(client.forward_backward(
                [probe.native.make_datum(record, credit, settings["loss_divisor"]) for record, credit in records],
                "ppo", probe.native.CLIPPING,
            ))
            audits = probe.native.audit_result(records, response)
            coin.save(OUT / "backward.json", dict(metrics=response.metrics, audits=audits))
            optimizer = await meter.wait(client.optim_step(tinker.AdamParams(
                learning_rate=rate, beta1=settings["adam_beta1"], beta2=settings["adam_beta2"],
                eps=settings["adam_eps"], weight_decay=0., grad_clip_norm=settings["grad_clip_norm"],
            )))
            coin.save(OUT / "optimizer.json", optimizer.model_dump(mode="json"))
            after = await probe.train_score(client, data, records, meter)
            coin.save(OUT / "after.json", after)
            probe.status("weight-probe-exporting-after")
            after_path = await export_adapter(client, "after", meter)
            result = compare(before_path, after_path, rate)
            coin.save(OUT / "report.json", dict(
                learning_rate=rate, heads_before=before["heads"], heads_after=after["heads"],
                log_odds_change=after["log_odds"] - before["log_odds"],
                grad_l2=optimizer.metrics["unclipped_grad_l2:mean"],
                tensor_differences=result, source=coin.digest(Path(__file__)),
            ))
            probe.status("weight-probe-complete")
            ok = True
        finally:
            try:
                await asyncio.wait_for(service.close("success" if ok else "errored"), timeout=30)
            except TimeoutError:
                coin.save(OUT / "close-timeout.json", dict(completed=ok, at=time.time()))
                if not ok:
                    raise


if __name__ == "__main__":
    try:
        asyncio.run(run())
    except BaseException as exc:
        coin.save(OUT / "interruption.json", dict(error=type(exc).__name__, reason=str(exc), at=time.time()))
        raise
