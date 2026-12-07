"""Add five preregistered rollout seeds to the 10% paired validation."""
import fcntl
import os
from pathlib import Path
import sys
import time

repo = Path(__file__).resolve().parents[2]
source = repo / "rl_rtg_sweep_20261204"
sys.path.insert(0, str(source))
import sweep
from evaluate import compare

root = Path.home() / "cluster-results/local/medchem-rl/rtg-followup-20261206/early-scaling-check"
original = root / "paired"
output = root / "extension"
output.mkdir(exist_ok=True)
with (output / "supervisor.lock").open("a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    plan = sweep.read(original / "plan.json")
    extra_seeds = list(range(22261406, 22261411))
    assert plan["split"] == "validation" and not set(extra_seeds) & set(plan["seeds"])
    sweep.save(output / "locked-plan.json", dict(plan, seeds=extra_seeds))
    while not (original / "complete.json").exists():
        monitor = sweep.read(root / "monitor.json")
        if monitor.get("phase") == "job_failed":
            raise RuntimeError("Original evaluation failed. See its interruption receipt.")
        sweep.status(output, "waiting_for_initial_five_seeds")
        time.sleep(30)
    env = os.environ.copy()
    env["TINKER_API_KEY"] = (Path.home() / ".config/tinker/api-key").read_text().strip()
    if not sweep.eval_job(output, source / "configs/10pct_standardized.json",
                          output / "paired", plan["policies"], plan["samplers"],
                          "validation", extra_seeds, "five_additional_seeds", env):
        raise SystemExit(1)
    arms = {arm: [sweep.read(path) for folder in (original, output / "paired")
                  for path in (folder / arm).glob("*/sample-*/result.json")]
            for arm in ("base", "selected")}
    assert all(len(records) == 100 for records in arms.values())
    sweep.save(output / "combined-comparison.json", compare(arms))
    sweep.save(output / "monitor.json", dict(status="complete", episodes=200))
