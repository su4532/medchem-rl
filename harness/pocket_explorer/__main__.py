"""Trusted operator CLI. Never expose this process to agent shell commands."""
import argparse
import json
from pathlib import Path

from .prepare import prepare
from .environment import Episode, evaluate, strict_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest="command", required=True)
    prep = subs.add_parser("prepare")
    prep.add_argument("--source", type=Path, required=True)
    prep.add_argument("--task", required=True)
    prep.add_argument("--episode", type=Path, required=True)
    prep.add_argument("--assays", type=int, default=100)
    prep.add_argument("--max-actions", type=int, default=32)
    prep.add_argument("--command-seconds", type=int, default=30)
    for name in ("act", "status", "evaluate"):
        sub = subs.add_parser(name); sub.add_argument("--episode", type=Path, required=True)
        if name == "act":
            sub.add_argument("--id", required=True); sub.add_argument("--json", required=True)
    args = p.parse_args()
    if args.command == "prepare":
        result = str(prepare(args.source, args.task, args.episode, args.assays,
                             args.max_actions, args.command_seconds))
    elif args.command == "act": result = Episode(args.episode).action(args.id, strict_json(args.json))
    elif args.command == "status": result = Episode(args.episode).observation()
    else: result = evaluate(args.episode)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__": main()
