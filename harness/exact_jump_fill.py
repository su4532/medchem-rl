"""Run a disjoint set of not-yet-created exact-jump episodes."""
from __future__ import annotations
import argparse
import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
from benchmark import digest, save
from exact_jump_benchmark import check, episode


async def guarded_episode(root, row, model, config):
    """Keep one provider failure from cancelling unrelated pilot episodes."""
    episode_dir = root / "episodes" / model / row["environment_id"]
    try:
        await episode(root, row, model, config)
        return {"episode": f"{model}/{row['environment_id']}", "status": "finished"}
    except Exception as exc:  # evidence is preserved; pilot episodes are never retried
        save(episode_dir / "infrastructure-interruption.json", {
            "kind": "infrastructure_interruption",
            "error_type": type(exc).__name__,
            "message": str(exc),
            "episode": f"{model}/{row['environment_id']}",
            "recorded_at": datetime.now(timezone.utc).isoformat(),
            "recorded_by": "fault-isolated supplemental scheduler",
            "retry_policy": "preserve unfinished evidence; do not retry",
        })
        return {"episode": f"{model}/{row['environment_id']}", "status": "interrupted"}

async def run(root, count, receipt):
    config = check(root)
    rows = json.loads((root / "manifest.private.json").read_text())["environments"]
    jobs = []
    for row in rows.values():
        for model in config["models"]:
            if not (root / "episodes" / model / row["environment_id"]).exists():
                jobs.append((row, model))
            if len(jobs) == count:
                break
        if len(jobs) == count:
            break
    save(root / receipt, dict(driver=str(Path(__file__).resolve()), driver_sha256=digest(__file__),
         kind="disjoint_parallel_fill", concurrency=len(jobs),
         jobs=[model + "/" + row["environment_id"] for row, model in jobs]))
    results = await asyncio.gather(
        *(guarded_episode(root, row, model, config) for row, model in jobs)
    )
    save(root / (receipt + ".results.json"), results)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--receipt", required=True)
    args = parser.parse_args()
    asyncio.run(run(args.root.resolve(), args.count, args.receipt))
