"""Locate an anomalous fixed-batch PPO step before or after sampler export."""
import argparse
import asyncio
import fcntl
import importlib.util
import math
from pathlib import Path
from statistics import mean
import time


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
ISOLATION = ROOT.parent / "rl_synthetic_coin_chunk_isolation_20261208"
MATCHED = ROOT.parent / "rl_synthetic_coin_exact_callback_probe_20261208"
spec = importlib.util.spec_from_file_location("coin_isolation", ISOLATION / "run.py")
isolation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(isolation)
coin = isolation.coin
native = isolation.native
RATES = (("lr_3e_6", 3e-6), ("lr_3e_7", 3e-7), ("lr_3e_8", 3e-8))


def status(phase, trial=None):
    coin.save(OUT / "progress.json", dict(phase=phase, trial=trial, updated_at=time.time()))


def inputs():
    for source in (ISOLATION, MATCHED, isolation.CONTROL, coin.REFERENCE):
        for name, expected in coin.read(source / "frozen-hashes.json").items():
            if coin.digest(source / name) != expected:
                raise ValueError(f"Frozen source drift in {source.name}/{name}")
    batch, chunks = isolation.inputs()
    records = chunks[0]
    receipt = coin.read(MATCHED / "results/batch-receipt.json")
    assert [record["seed"] for record, _ in records] == receipt["seeds"]
    assert [[advantage] for _, advantage in records] == receipt["advantages"]
    assert all(record["input_ids"] == batch["candidate"]["prompt_ids"] for record, _ in records)
    return batch["candidate"], records


def make_score_data(records):
    return [
        coin.tinker.Datum(
            model_input=coin.tinker.ModelInput.from_ints(record["input_ids"]),
            loss_fn_inputs={
                "target_tokens": record["input_ids"][1:] + record["output_ids"],
                "weights": [0.] * (len(record["input_ids"]) - 1) + [1.],
            },
        )
        for record, _ in records
    ]


async def train_score(client, score_data, records, meter):
    result = await meter.wait(client.forward(score_data, "cross_entropy"))
    lanes = {"A": [], "B": []}
    for (record, _), output in zip(records, result.loss_fn_outputs, strict=True):
        values = output["logprobs"].to_torch().flatten()
        if values.numel() != len(record["input_ids"]):
            raise RuntimeError("Unexpected scoring output shape")
        score = float(values[-1])
        if not math.isfinite(score):
            raise RuntimeError("Nonfinite training log probability")
        lanes[record["label"]].append(score)
    log_odds = mean(lanes["A"]) - mean(lanes["B"])
    return dict(logprobs=lanes, log_odds=log_odds, heads=1 / (1 + math.exp(-log_odds)))


async def trial(name, learning_rate, candidate, records, initial, baseline):
    folder = OUT / name
    folder.mkdir(exist_ok=True)
    result_path = folder / "result.json"
    if result_path.exists():
        return coin.read(result_path)
    fixed = coin.read(MATCHED / "results/settings.json")
    fixed["learning_rate"] = learning_rate
    coin.save(folder / "settings.json", fixed)
    config = dict(coin.C, **fixed, display_name=f"Coin fixed-batch training-side probe {name}")
    meter = coin.Meter(folder / "usage.json", 1)
    backend = coin.NativeBackend(config, meter)
    score_data = make_score_data(records)
    receipt = folder / "sampler.json"
    ok = False
    try:
        if receipt.exists():
            backend.service = coin.tinker.ServiceClient(display_name=config["display_name"] + " score")
            sampler_path = coin.read(receipt)["path"]
        else:
            status("restoring", name)
            await coin.require_training_slot()
            await backend.connect(initial["state"])
            status("scoring-before-step", name)
            before = await train_score(backend.training, score_data, records, meter)
            coin.save(folder / "before.json", before)
            if abs(before["log_odds"] - baseline) > 0.01:
                raise RuntimeError("Training client did not reproduce starting policy")

            async def restore(path):
                await backend.close(False)
                backend.service = None
                await backend.connect(path)

            status("one-native-backward-and-optimizer-step", name)
            summary, optimizer = await native.guarded_update(
                backend.training, [records], config, initial["state"], restore,
                pipeline_depth=1, await_call=meter.wait,
            )
            coin.save(folder / "backward.json", summary)
            coin.save(folder / "optimizer.json", optimizer.model_dump(mode="json"))
            status("scoring-after-step-before-export", name)
            after = await train_score(backend.training, score_data, records, meter)
            coin.save(folder / "after.json", after)
            status("exporting-sampler", name)
            snapshot = await meter.wait(backend.training.save_weights_for_sampler(name))
            sampler_path = snapshot.path
            coin.save(receipt, dict(path=sampler_path))
        status("scoring-exported-sampler", name)
        sampler = await meter.wait(backend.service.create_sampling_client(model_path=sampler_path))
        scores = [
            await coin.score(sampler, meter, candidate["prompt_ids"], candidate["token_ids"])
            for _ in range(2)
        ]
        before = coin.read(folder / "before.json")
        after = coin.read(folder / "after.json")
        exported = mean(score["log_odds_heads"] for score in scores)
        output = dict(
            learning_rate=learning_rate, training_heads_before=before["heads"],
            training_heads_after=after["heads"], sampler_heads_after=mean(s["conditional_heads"] for s in scores),
            training_log_odds_change=after["log_odds"] - before["log_odds"],
            sampler_log_odds_change=exported - baseline,
            sampler_minus_training_log_odds=exported - after["log_odds"],
            grad_l2=coin.read(folder / "optimizer.json")["metrics"]["unclipped_grad_l2:mean"],
            scores=scores,
        )
        coin.save(result_path, output)
        ok = True
    finally:
        await coin.close_completed(backend, ok, folder)
    return output


async def run():
    with (OUT / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (OUT / "report.json").exists():
            return
        candidate, records = inputs()
        initial = coin.read(coin.REFERENCE / "private/shared-initial.json")
        baseline = coin.read(isolation.CONTROL / "results/report.json")["mean_log_odds_heads"]["initial"]
        trials = {}
        for name, rate in RATES:
            trials[name] = await trial(name, rate, candidate, records, initial, baseline)
        coin.save(OUT / "report.json", dict(trials=trials, initial_sampler_log_odds=baseline,
                                          records=len(records), source=coin.digest(Path(__file__))))
        status("complete")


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
        _, records = inputs()
        data = make_score_data(records)
        assert all(d.model_input.to_ints() == r["input_ids"] for d, (r, _) in zip(data, records, strict=True))
        print(f"Verified frozen sources, coin batch and target alignment for {len(data)} records.")
