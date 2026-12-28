"""After the training lock closes, audit committed outcomes. No optimization calls."""

import json
import time
from datetime import datetime, timezone
import subprocess
import sys
from analyze import OUT, D, write, get
from progress import progress, active
import position


def main():
    while active():
        time.sleep(12)
    time.sleep(12)
    if active():
        raise RuntimeError("Another launch in progress")
    progress()
    position.report()
    if get(OUT / "progress.json")["stage"] != "complete":
        raise RuntimeError(
            "Runner exited before completion. No training action taken by audit."
        )
    subprocess.run([sys.executable, "-B", str(D / "replay.py")], cwd=D, check=True)
    import tinker

    client = tinker.RestClient()
    files = {}
    for name in ("plan", "greedy"):
        s = get(OUT / name / "done.json")
        files[name] = {}
        for kind in ("training", "sampler"):
            path = s[kind]
            model = path.split("/")[2]
            run = client.get_training_run(model).result(timeout=90)
            assert (
                not run.corrupted
                and run.base_model == get(OUT / "plan.json")["config"]["base"]
                and run.lora_rank == 8
            )
            xs = client.list_checkpoints(model).result(timeout=90).checkpoints
            (ckpt,) = [item for item in xs if item.tinker_path == path]
            assert (
                not ckpt.public
                and ckpt.expires_at
                and ckpt.expires_at > datetime.now(timezone.utc)
            )
            files[name][kind] = ckpt.model_dump(mode="json")
    write(OUT / "verified-checkpoints.json", json.dumps(files, indent=2) + "\n")
    s = [
        "# Replay and checkpoint verification",
        "",
        "The two paired runs passed the local token, likelihood, label, optimizer, choice and reward replay. Both final optimizer states and sampler checkpoints were present and private at the time of the check.",
        "",
    ]
    for name, pair in files.items():
        for kind, record in pair.items():
            s += [
                f"**{name} {kind}** · expires {record['expires_at']}",
                "",
                f"`{record['tinker_path']}`",
                "",
            ]
    s += [
        "[Results](RESULTS.md) · [Position analysis](position.md) · [Checkpoint metadata](results/verified-checkpoints.json)"
    ]
    write(D / "verification.md", "\n".join(s) + "\n")
    write(
        D / "progress.md",
        (D / "progress.md").read_text()
        + "\n[Final replay and checkpoint verification](verification.md)\n",
    )
    print("Verified complete", datetime.now(timezone.utc).isoformat())


if __name__ == "__main__":
    main()
