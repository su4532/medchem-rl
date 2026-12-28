"""Run the same control where partial-credit sequences have baseline support."""
import asyncio
import importlib.util
import math
from pathlib import Path
import time


ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("aba_variant", ROOT / "variant_run.py")
variant = importlib.util.module_from_spec(spec)
spec.loader.exec_module(variant)
coin = variant.coin
source = ROOT / "results" / "selected"
variant.OUT = ROOT / "results" / "partial-credit"
variant.STATUS = variant.OUT / "progress.json"


async def run():
    variant.OUT.mkdir(exist_ok=True)
    selected = variant.OUT / "selected-prompt.json"
    if not selected.exists():
        choices = coin.read(source / "prompt-screen.json")
        eligible = [row for row in choices if row["valid_mass"] >= .8 and .04 <= row["exact_probability"] <= .75]
        for row in eligible:
            row["partial_reward_mass"] = math.fsum(
                seq["probability"] for seq in row["rows"] if 0 < variant.reward(seq["label"]) < 1
            )
        choice = max(eligible, key=lambda row: row["partial_reward_mass"])
        coin.save(selected, {key: value for key, value in choice.items() if key not in ("rows", "encodings")})
        coin.save(variant.OUT / "selection.json", dict(
            criterion="maximum partial-credit probability mass among screened eligible prompts",
            candidates=[dict(prompt=row["prompt"], mass=row["partial_reward_mass"]) for row in eligible],
            source=coin.digest(Path(__file__)),
        ))
    await variant.run()


if __name__ == "__main__":
    try:
        asyncio.run(run())
    except BaseException as exc:
        coin.save(variant.OUT / "interruption.json", dict(error=type(exc).__name__, reason=str(exc), at=time.time()))
        raise
