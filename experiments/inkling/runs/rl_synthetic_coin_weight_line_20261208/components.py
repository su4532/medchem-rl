"""Isolate attention and expert contributions of the same measured update."""
import asyncio
import fcntl
import importlib.util
from pathlib import Path
import time

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file


ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("weight_line", ROOT / "run.py")
line = importlib.util.module_from_spec(spec)
spec.loader.exec_module(line)
coin = line.coin
tinker = line.tinker
OUT = line.OUT / "components"
COMPONENTS = {"attention_delta": ".attn.", "expert_delta": ".mlp.experts."}


def component_adapter(selector, destination):
    tensors = {}
    changed = 0
    with safe_open(line.WEIGHTS / "before.safetensors", framework="np") as before:
        with safe_open(line.WEIGHTS / "after.safetensors", framework="np") as after:
            if before.keys() != after.keys() or before.metadata() != after.metadata():
                raise RuntimeError("The two adapters use different tensor layouts")
            for name in before.keys():
                if sum(part in name for part in COMPONENTS.values()) != 1:
                    raise RuntimeError(f"Unclassified tensor {name}")
                w0 = before.get_tensor(name)
                if selector in name:
                    w1 = after.get_tensor(name)
                    tensors[name] = w1
                    changed += int(np.count_nonzero(w1 != w0))
                else:
                    tensors[name] = w0
            save_file(tensors, destination, metadata=before.metadata())
    return changed


async def run():
    OUT.mkdir(exist_ok=True)
    with (line.OUT / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (OUT / "report.json").exists():
            return
        _, records = line.probe.inputs()
        initial = coin.read(line.OUT / "report.json")
        compact = [next((r, a) for r, a in records if r["label"] == label) for label in ("A", "B")]
        reference = coin.read(line.OUT / "offline-module-contributions.json")
        meter = coin.Meter(OUT / "usage.json", 1)
        rest = tinker.RestClient()
        results = {}
        for name, selector in COMPONENTS.items():
            dst = OUT / name
            dst.mkdir(exist_ok=True)
            saved = dst / "result.json"
            if saved.exists():
                results[name] = coin.read(saved)
                continue
            meter.check()
            file = dst / "adapter_model.safetensors"
            counts = dst / "intervention.json"
            if not counts.exists():
                n = await asyncio.to_thread(component_adapter, selector, file)
                ref_group = "attention" if name == "attention_delta" else "expert_mlp"
                if n != reference[ref_group]["changed_weights"]:
                    raise RuntimeError("Component delta differs from source measurement")
                coin.save(counts, dict(selector=selector, changed_weights=n, sha256=coin.digest(file)))
            if coin.read(counts)["sha256"] != coin.digest(file):
                raise RuntimeError("Component adapter differs from its manifest")
            line.progress("uploading-component", name)
            with (dst / "upload.lock").open("a") as upload_lock:
                await asyncio.to_thread(fcntl.flock, upload_lock, fcntl.LOCK_EX)
                path = await line.upload(f"components/{name}", 1., rest, meter)
            line.progress("loading-component", name)
            await coin.require_training_slot()
            service = tinker.ServiceClient(display_name=f"Coin fixed weight component {name}")
            ok = False
            try:
                client = await meter.wait(service.create_training_client_from_state(path))
                info = client.get_info().model_dump(mode="json")
                if info["model_data"]["model_name"] != coin.FREE_MODEL or info["lora_rank"] != coin.C["rank"]:
                    raise RuntimeError("Unexpected base model or adapter rank")
                line.progress("scoring-component", name)
                full = await line.probe.train_score(client, line.probe.make_score_data(records), records, meter)
                pair = await line.probe.train_score(client, line.probe.make_score_data(compact), compact, meter)
                results[name] = dict(train_run=client.model_id, heads=full["heads"],
                                     log_odds_change=full["log_odds"] - initial["baseline"],
                                     pair_minus_24=pair["log_odds"] - full["log_odds"],
                                     **coin.read(counts))
                coin.save(saved, results[name])
                ok = True
            finally:
                try:
                    await asyncio.wait_for(service.close("success" if ok else "errored"), timeout=30)
                except TimeoutError:
                    coin.save(dst / "close-timeout.json", dict(completed=ok, at=time.time()))
                    if not ok:
                        raise
        total = initial["observed_full_update"]
        component_sum = sum(result["log_odds_change"] for result in results.values())
        coin.save(OUT / "report.json", dict(
            components=results, full_delta=total, sum_of_component_deltas=component_sum,
            interaction_residual=total - component_sum, source=coin.digest(Path(__file__)),
        ))
        line.progress("components-complete")


if __name__ == "__main__":
    try:
        asyncio.run(run())
    except BaseException as exc:
        coin.save(OUT / "interruption.json", dict(error=type(exc).__name__, reason=str(exc), at=time.time()))
        raise
