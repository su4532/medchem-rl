"""Local passive progress and report writer. Never submits a training request."""

from analyze import D, OUT, get, render, collect, write, names, labels
import json
import time
import sys
import fcntl


def active():
    with (OUT / "run.lock").open("r") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        return False


def progress():
    p = get(OUT / "progress.json")
    ev = [
        json.loads(line)
        for line in (OUT / "events.jsonl").read_text().splitlines()
        if line.endswith("}")
    ]
    done = p["stage"] == "complete"
    status = (
        "Complete"
        if done
        else ("Active" if active() else "Interrupted. See the run log before resuming.")
    )
    states = [
        "# Synthetic acquisition · " + status,
        "",
        f"Most recent event at {p['at'][:19].replace('T', ' ')} UTC. "
        + " · ".join(str(p[k]) for k in ("arm", "stage", "step", "batch") if k in p)
        + ".",
        "",
        "| Model | Optimizer steps | Last saved step | Evaluation requests completed |",
        "|---|---:|---:|---:|",
    ]
    for model in names:
        saved = OUT / model / "resume.json"
        ckpt = get(saved)["step"] if saved.exists() else "—"
        steps = [q for q in ev if q.get("stage") == "updated" and q["arm"] == model]
        st = (
            f"{max((q['step'] for q in steps), default=0)} / 16"
            if model != "base"
            else "—"
        )
        tags = {f.name for f in OUT.glob("*/*/" + model + "-*.output.json.gz")}
        states.append(f"| {labels[model]} | {st} | {ckpt} | {len(tags)} / 20 |")
    states += [
        "",
        "Each evaluation request covers 48 paired A/B choices. The two feedback conditions share the first round. Both adapters use the free 65,536-token route and have 591 matched training examples.",
    ]
    if any((OUT / "eval" / n / "done.json").exists() for n in names):
        r = collect()
        write(OUT / "summary.json", json.dumps(r, indent=2) + "\n")
        write(D / "RESULTS.md", render(r))
        states += ["", "[Results for evaluated models](RESULTS.md)"]
    for arm in ("plan", "greedy"):
        f = OUT / arm / "resume.json"
        if not f.exists():
            continue
        s = get(f)
        losses = s["steps"]
        states += [
            "",
            "## " + labels[arm],
            "",
            f"Mean cross-entropy over {sum(e['n'] for e in losses)} checkpointed decisions was {sum(e['n'] * e['ce'] for e in losses) / sum(e['n'] for e in losses):.3f}.",
            "",
            f"Optimizer state `{s['training']}`",
        ]
        if s["sampler"]:
            states += ["", f"Sampler `{s['sampler']}`"]
    states += [
        "",
        "[Experiment design](README.md) · [Event log](results/events.jsonl) · [Run log](results/run.log)",
    ]
    write(D / "progress.md", "\n".join(states) + "\n")
    return done or not active()


if __name__ == "__main__":
    while True:
        stop = progress()
        if stop or "--watch" not in sys.argv:
            break
        time.sleep(10)
