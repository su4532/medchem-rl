"""File-based broker CLI; private environment/state files never go to a policy."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path

from .data import save
from .environment import Episode, InvalidAction, parse


@contextmanager
def exclusive_lock(stream):
    """Hold a one-byte advisory lock on Unix or Windows for this process."""
    try:
        import fcntl
    except ImportError:
        import msvcrt
        stream.seek(0, 2)
        if stream.tell() == 0:
            stream.write("\0")
            stream.flush()
        stream.seek(0)
        msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
        try:
            yield
        finally:
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        fcntl.flock(stream, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def main():
    p = argparse.ArgumentParser(description="multienv two-mode measured assay environment")
    p.add_argument("command", choices=("init", "observe", "step", "evaluate"))
    p.add_argument("--environment", type=Path, required=True)
    p.add_argument("--state", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--action", type=Path)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--request-id")
    p.add_argument("--expected-revision", type=int)
    p.add_argument("--trajectory", type=Path)
    args = p.parse_args()
    paths = [args.environment.resolve(), args.state.resolve(), args.output.resolve()]
    if len(set(paths)) != len(paths) or args.action and args.action.resolve() in paths:
        p.error("Environment, state, observation, and action paths must be distinct")
    if args.trajectory and args.trajectory.resolve() in paths + ([args.action.resolve()] if args.action else []):
        p.error("Trajectory path must be distinct from input/output files")
    args.state.parent.mkdir(parents=True, exist_ok=True)
    # Serialize retries and stale-revision checks across independent CLI workers.
    with Path(str(args.state) + ".lock").open("a+") as lock:
        with exclusive_lock(lock):
            execute(args, p)


def execute(args, p):
    data = json.loads(args.environment.read_text())
    if args.command == "init":
        if args.state.exists():
            p.error("State already exists; use observe or a new state path")
        ep = Episode(data, seed=args.seed)
        save(args.state, ep.state())
        value = ep.observation()
    else:
        ep = Episode.restore(data, json.loads(args.state.read_text()))
        if args.command == "observe":
            value = ep.observation()
        elif args.command == "evaluate":
            if not ep.terminal:
                p.error("Private evaluation is available through CLI only after termination")
            value = ep.evaluate()
        else:
            if args.action is None:
                p.error("step requires --action PATH")
            try:
                action = parse(args.action.read_text())
                value = ep.step(action, request_id=args.request_id, expected_revision=args.expected_revision)
            except InvalidAction as exc:
                value = dict(error=str(exc), observation=ep.observation())
            else:
                save(args.state, ep.state())
            if args.trajectory:
                args.trajectory.parent.mkdir(parents=True, exist_ok=True)
                with args.trajectory.open("a") as stream:
                    stream.write(json.dumps(dict(request_id=args.request_id, action_text=args.action.read_text(),
                        response=value), ensure_ascii=False, allow_nan=False) + "\n")
    save(args.output, value)


if __name__ == "__main__":
    main()
