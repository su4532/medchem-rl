"""Run a random policy through the actual subprocess protocol on the frozen panel.

This checks harness plumbing, not frontier-model performance. The policy reads
only controller stdout; measurements/graphs remain inside controller processes.
"""
import argparse
import hashlib
import json
import random
import selectors
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    results = []
    for name in ("pim1", "cdk9", "p2x3", "syk", "jak1", "moonshot"):
        run_dir = args.output / name
        command = [sys.executable, "-B", str(HERE / "run.py"), "--manifest", str(args.manifest.resolve()),
                   "--environment", name, "--run-dir", str(run_dir), "--budget", "20", "--seed", "0"]
        proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True)
        rng = random.Random(42)
        selector = selectors.DefaultSelector()
        selector.register(proc.stdout, selectors.EVENT_READ)
        decisions = 0
        try:
            while True:
                if not selector.select(timeout=30):
                    raise RuntimeError("Controller observation timeout")
                line = proc.stdout.readline()
                if not line:
                    raise RuntimeError("Controller exited before completion: " + proc.stderr.read())
                message = json.loads(line)
                obs = message["observation"]
                if len(obs["observed"]) != decisions + 1 or obs["query_count"] != decisions:
                    raise RuntimeError("Acquisition count mismatch")
                if obs["terminated"]:
                    break
                candidates = obs["candidates"]
                if not 1 <= len(candidates) <= 8 or len({c["id"] for c in candidates}) != len(candidates):
                    raise RuntimeError("Invalid candidate menu")
                action = rng.choice(candidates)["id"]
                proc.stdin.write(json.dumps({"action": action}) + "\n")
                proc.stdin.flush()
                decisions += 1
            proc.stdin.close()
            returncode = proc.wait(timeout=10)
            if returncode != 0:
                raise RuntimeError(proc.stderr.read())
        finally:
            selector.close()
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            proc.stdout.close()
            proc.stderr.close()
            if not proc.stdin.closed:
                proc.stdin.close()
        metrics = json.loads((run_dir / "evaluation.private.json").read_text())
        if decisions != 20 or metrics["run_status"] != "complete":
            raise RuntimeError("Smoke episode did not finish 20 acquisitions")
        results.append({"environment": name, "queries": decisions,
                        "run_status": metrics["run_status"],
                        "short_menu_rounds": metrics["short_menu_rounds"],
                        "messages_sha256": hashlib.sha256((run_dir / "messages.jsonl").read_bytes()).hexdigest(),
                        "run_directory": str(run_dir.resolve())})
        print(json.dumps(results[-1]), flush=True)
    report = {"scope": "Subprocess protocol smoke with a random policy; no LLM inference or RL training.",
              "manifest": str(args.manifest.resolve()),
              "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
              "episodes": results, "total_queries": sum(r["queries"] for r in results)}
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
