"""Independent five-seed validation of the fixed group-eight scaling checkpoint."""
import fcntl
import os
from pathlib import Path
import sys

repo = Path(__file__).resolve().parents[2]
source = repo / "rl_rtg_sweep_20261204"
sys.path.insert(0, str(source))
import sweep

results = Path.home() / "cluster-results/local/medchem-rl/rtg-followup-20261206"
output = results / "early-scaling-check"
output.mkdir(exist_ok=True)
with (output / "supervisor.lock").open("a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    screen = results / "screens/10pct_standardized"
    policies = {
        "base": sweep.read(screen / "progress.json")["initial_checkpoint"],
        "selected": sweep.read(screen / "evaluations/group-008/receipt.json")["checkpoint"],
    }
    paths = sweep.read(screen / "sampler-paths.json")
    env = os.environ.copy()
    env["TINKER_API_KEY"] = (Path.home() / ".config/tinker/api-key").read_text().strip()
    success = sweep.eval_job(output, source / "configs/10pct_standardized.json",
                             output / "paired", policies, {p: paths[p] for p in policies.values()},
                             "validation", list(range(22261401,22261406)), "scaling_confirmation", env)
    if not success:
        raise RuntimeError("Check worker interruption receipt")
    sweep.save(output / "monitor.json", {"status":"complete","comparison":"paired/comparison.json"})
