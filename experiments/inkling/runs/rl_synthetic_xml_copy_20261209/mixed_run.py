"""Repeat XML copying on training integers with verified reward variation."""
import asyncio
from collections import defaultdict
import importlib.util
from pathlib import Path
import random
import shutil
import time


ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("xml_runner", ROOT / "run.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
coin = runner.coin
prior = runner.OUT
runner.OUT = prior / "mixed-training"
runner.UPDATES = 8
runner.CONFIG = dict(runner.CONFIG, learning_rate=3e-6, display_name="XML copy mixed-reward follow-up")


def prepare():
    runner.OUT.mkdir(exist_ok=True)
    mode = coin.read(prior / "selection.json")["mode"]
    initial_policy = coin.read(prior / "final-sampler.json")
    original = coin.read(prior / "report.json")
    if original["updates"] != initial_policy["completed"] or original["mode"] != mode:
        raise RuntimeError("The first experiment's provenance differs")
    baseline_path = coin.read(coin.REFERENCE / "private/shared-initial.json")["sampler"]
    scores = defaultdict(list)
    sources = [*(prior / "screen" / mode).glob("*.json"),
               *prior.glob("training/*/step-01/draw-*/*.json")]
    for path in sources:
        row = coin.read(path)
        if row["behavior_version"] == baseline_path:
            scores[row["number"]].append(row["clean_copy"])
    eligible = sorted(number for number, copied in scores.items()
                      if sum(copied) >= 2 and len(copied) - sum(copied) >= 2)
    if len(eligible) < runner.GROUPS or set(eligible) & set(runner.HELD_OUT):
        raise RuntimeError("Insufficient independent mixed-reward training examples")
    rng = random.Random(862635)
    runner.TRAIN = [
        number for _ in range(runner.UPDATES * 2)
        for number in rng.sample(eligible, runner.GROUPS)
    ]
    coin.save(runner.OUT / "mix-design.json", dict(
        training_support={number: dict(xml_successes=sum(scores[number]), samples=len(scores[number]))
                          for number in eligible},
        source=coin.digest(Path(__file__)), changes=["training integers with measured baseline reward diversity",
                                                      "AdamW learning rate lowered from 1e-5 to 3e-6"],
        held_out_same_as_first_run=True,
    ))
    if not (runner.OUT / "selection.json").exists():
        shutil.copy2(prior / "selection.json", runner.OUT / "selection.json")
        shutil.copytree(prior / "baseline", runner.OUT / "baseline", dirs_exist_ok=True)


if __name__ == "__main__":
    try:
        prepare()
        asyncio.run(runner.run())
    except BaseException as exc:
        coin.save(runner.OUT / "interruption.json", dict(error=type(exc).__name__, reason=str(exc), at=time.time()))
        raise
