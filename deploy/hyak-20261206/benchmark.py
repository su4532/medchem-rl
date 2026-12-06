"""Time one eight-rollout Qwen group with the historical trainer."""
import argparse
import json
from pathlib import Path
import sys
from time import monotonic

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "rl_elite_batched"))
from train import Runner, save

torch.set_num_threads(8)
output = Path("timing")
start = monotonic()
runner = Runner(argparse.Namespace(
    output=output, seed=20261126, learning_rate=1e-5, wall_hours=1.5,
    group_size=8, max_new_tokens=4096, max_sequence_tokens=32768,
))
setup_seconds = monotonic() - start
start = monotonic()
runner.train_group(0)
torch.cuda.synchronize()
seconds = monotonic() - start
metric = json.loads((output / "train/group-000/metrics.json").read_text())
save(output / "benchmark.json", {
    "model": "Qwen3-8B", "gpu": torch.cuda.get_device_name(),
    "rollouts": 8, "model_load_seconds": setup_seconds, "group_seconds": seconds,
    "optimizer_step": metric["optimizer_step"], "rewards": metric["rewards"],
    "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
    "protocol": "Historical Qwen trainer with terminal binary reward",
})
