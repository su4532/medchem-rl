"""Score a single measured Adam update scaled along a fixed weight direction."""
import argparse
import asyncio
import fcntl
import importlib.util
from pathlib import Path
import time

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
EVIDENCE = ROOT.parent / "rl_synthetic_coin_training_side_probe_20261208"
WEIGHTS = EVIDENCE / "results" / "weight_probe"
spec = importlib.util.spec_from_file_location("training_probe", EVIDENCE / "run.py")
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)
coin = probe.coin
tinker = coin.tinker
POINTS = (
    ("baseline", 0.), ("full_update", 1.), ("baseline_repeat", 0.),
    ("plus_sixteenth", 0.0625), ("minus_sixteenth", -0.0625),
    ("plus_quarter", 0.25), ("minus_quarter", -0.25), ("plus_half", 0.5),
)


def progress(phase, point=None):
    coin.save(OUT / "progress.json", dict(phase=phase, point=point, updated_at=time.time()))


def endpoint(name):
    return coin.read(WEIGHTS / f"{name}-path.json")["path"]


def scaled_adapter(scale, output):
    tensors = {}
    changed = 0
    with safe_open(WEIGHTS / "before.safetensors", framework="np") as before:
        with safe_open(WEIGHTS / "after.safetensors", framework="np") as after:
            if before.keys() != after.keys() or before.metadata() != after.metadata():
                raise RuntimeError("Adapter endpoints have different formats")
            metadata = before.metadata()
            for name in before.keys():
                w0, w1 = before.get_tensor(name), after.get_tensor(name)
                if w0.dtype != np.float32 or w1.dtype != np.float32 or w0.shape != w1.shape:
                    raise RuntimeError(f"Invalid tensor {name}")
                delta = w1 - w0
                if np.any((w0 != 0) & (delta != 0)):
                    raise RuntimeError("The measured update changed a nonzero initial weight")
                tensors[name] = w0 + np.float32(scale) * delta
                changed += int(np.count_nonzero(delta))
    expected = coin.read(WEIGHTS / "report.json")["tensor_differences"]["changed"]
    if changed != expected:
        raise RuntimeError("Measured update does not match the source weight audit")
    save_file(tensors, output, metadata=metadata)


async def check_free(rest, meter):
    caps = await meter.wait(rest.get_server_capabilities())
    if coin.FREE_MODEL not in str(caps):
        raise RuntimeError("Free Inkling route is unavailable")
    usage = await meter.wait(tinker.AdminClient().get_current_checkpoint_storage_usage())
    if (usage.effective_rate_usd_per_gigabyte_month != 0
            or sum(item.checkpoint_count for item in usage.data) >= 93
            or sum(item.size_bytes for item in usage.data) >= 96_000_000_000):
        raise RuntimeError("Insufficient free checkpoint headroom")


async def upload(name, scale, rest, meter):
    folder = OUT / name
    folder.mkdir(exist_ok=True)
    receipt = folder / "receipt.json"
    if receipt.exists():
        return coin.read(receipt)["path"]
    await check_free(rest, meter)
    meter.check()
    point = folder / "adapter_model.safetensors"
    plan = folder / "manifest.json"
    staged = folder / "uploaded.json"
    if not point.exists():
        await asyncio.to_thread(scaled_adapter, scale, point)
    digest = coin.digest(point)
    if plan.exists() and coin.read(plan)["sha256"] != digest:
        raise RuntimeError("Fixed adapter point changed")
    coin.save(plan, dict(scale=scale, sha256=digest, bytes=point.stat().st_size))
    if staged.exists():
        upload_id = coin.read(staged)["upload_id"]
    else:
        config = tinker.types.LoraConfig(**{key: coin.C[key] for key in
            ("rank", "seed", "train_mlp", "train_attn", "train_unembed")})
        job = await meter.wait(rest.external_weights_upload_start(coin.FREE_MODEL, config))
        if set(job.urls) != {"adapter_model.safetensors"}:
            raise RuntimeError(f"Unexpected Tinker upload files: {sorted(job.urls)}")
        try:
            await asyncio.to_thread(job.urls["adapter_model.safetensors"].upload, point)
        except Exception as exc:
            raise RuntimeError(f"Adapter PUT failed with {type(exc).__name__}") from None
        upload_id = job.upload_id
        coin.save(staged, dict(upload_id=upload_id))
    completed = await meter.wait(rest.external_weights_upload_finish(upload_id))
    coin.save(receipt, dict(path=completed.tinker_path, scale=scale, sha256=digest))
    await meter.wait(rest.set_checkpoint_ttl_from_tinker_path(completed.tinker_path, 7200))
    return completed.tinker_path


async def score(client, records, meter):
    full = await probe.train_score(client, probe.make_score_data(records), records, meter)
    pair = [next((r, a) for r, a in records if r["label"] == label) for label in ("A", "B")]
    compact = await probe.train_score(client, probe.make_score_data(pair), pair, meter)
    return dict(training_24=full, training_pair=compact,
                pair_minus_24_log_odds=compact["log_odds"] - full["log_odds"])


async def run():
    with (OUT / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (OUT / "report.json").exists():
            return
        _, records = probe.inputs()
        report = coin.read(WEIGHTS / "report.json")
        if report["source"] != coin.digest(EVIDENCE / "weight_probe.py"):
            raise RuntimeError("The source adapter probe differs from its recorded source")
        targets = {0.: endpoint("before"), 1.: endpoint("after")}
        meter = coin.Meter(OUT / "usage.json", 1)
        rest = tinker.RestClient()
        await check_free(rest, meter)
        await coin.require_training_slot()
        service = None
        results = {}
        ok = False
        try:
            for name, scale in POINTS:
                result_path = OUT / name / "result.json"
                if result_path.exists():
                    results[name] = coin.read(result_path)
                    continue
                if scale not in targets:
                    progress("uploading-interpolated-adapter", name)
                    targets[scale] = await upload(name, scale, rest, meter)
                path = targets[scale]
                progress("loading-weights", name)
                await coin.require_training_slot()
                service = tinker.ServiceClient(display_name="Coin fixed adapter direction")
                client = await meter.wait(service.create_training_client_from_state(path))
                info = client.get_info().model_dump(mode="json")
                if info["model_data"]["model_name"] != coin.FREE_MODEL or info["lora_rank"] != coin.C["rank"]:
                    raise RuntimeError("Unexpected base model or adapter rank")
                progress("scoring-frozen-weights", name)
                scores = await score(client, records, meter)
                if scale in (0., 1.):
                    expected = report["heads_before" if scale == 0 else "heads_after"]
                    if abs(expected - scores["training_24"]["heads"]) > 0.002:
                        raise RuntimeError("Reloaded endpoint failed to reproduce its original score")
                results[name] = dict(scale=scale, train_run=client.model_id, **scores)
                coin.save(result_path, results[name])
                try:
                    await asyncio.wait_for(service.close("success"), timeout=30)
                except TimeoutError:
                    coin.save(OUT / name / "close-timeout.json", dict(completed=True, at=time.time()))
                service = None
            baseline = results["baseline"]["training_24"]["log_odds"]
            odd_slopes = {}
            for label, h in (("sixteenth", .0625), ("quarter", .25)):
                plus = results[f"plus_{label}"]["training_24"]["log_odds"]
                minus = results[f"minus_{label}"]["training_24"]["log_odds"]
                odd_slopes[label] = (plus - minus) / (2 * h)
            coin.save(OUT / "report.json", dict(
                points=results, baseline=baseline, central_directional_slopes=odd_slopes,
                observed_full_update=results["full_update"]["training_24"]["log_odds"] - baseline,
                source=coin.digest(Path(__file__)),
            ))
            progress("complete")
            ok = True
        finally:
            if service is not None:
                try:
                    await asyncio.wait_for(service.close("success" if ok else "errored"), timeout=30)
                except TimeoutError:
                    coin.save(OUT / "close-timeout.json", dict(completed=ok, at=time.time()))
                    if not ok:
                        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if args.run:
        try:
            asyncio.run(run())
        except BaseException as exc:
            coin.save(OUT / "interruption.json", dict(error=type(exc).__name__, reason=str(exc), at=time.time()))
            raise
    else:
        _, records = probe.inputs()
        print(f"Verified the same {len(records)} frozen decisions and both adapter endpoints.")
