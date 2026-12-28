"""Exploratory diagnostics on locked outputs, using the known simulator only."""

from collections import Counter
from statistics import mean
import json
from analyze import D, OUT, names, labels, get, ci_delta, write, view
from worlds import solve, winner, fixed, posterior, step


def losses(r, h):
    w = r["w"]
    assert len(h) == 4
    d = []
    for i, (a, v) in enumerate(h):
        assert step(w, h[:i], a, r["truth"])[-1] == (a, v)
        now, end, n = solve(w, h[:i])
        assert max(end) >= max(fixed(w, h[:i]))
        d.append((max(end) - end[a]) / n)
    assert posterior(w, h)[1] == max([2] + [y for a, y in h])
    return d


def analyze():
    ds = get(D / "worlds.json")
    out = {}
    paired = {}
    ret = {}
    natural = ds["natural"]
    for arm in names:
        folder = OUT / "eval" / arm
        if not (folder / "done.json").exists():
            continue
        rec = {}
        for mode in ["true", "hidden"]:
            hist = get(folder / (mode + "-episodes.json"))
            rows = [losses(r, h) for r, h in zip(natural, hist, strict=True)]
            costs = list(map(sum, rows))
            rec[mode] = dict(mean_loss=mean(costs), by_turn=list(map(mean, zip(*rows))))
            if mode == "true":
                ret[arm] = costs
        out[arm] = rec
    for x, y in [("plan", "base"), ("plan", "greedy")]:
        if x in ret and y in ret:
            paired[x + "_minus_" + y] = ci_delta(ret[x], ret[y])
    summary = dict(arms=out, loss_differences=paired)
    if "greedy" in out:
        choices = {k: get(OUT / "eval" / k / "fork.json")["choices"] for k in names}
        grid = {}
        for kind in ["agree", "probe"]:
            stats = Counter()
            for i, r in enumerate(ds["test"]):
                if r["stratum"] != kind:
                    continue
                key = winner(solve(r["w"])[1])
                a = choices["plan"][i] == key
                b = choices["greedy"][i] == key
                stats[
                    ["neither", "greedy_only", "plan_only", "both"][int(a) * 2 + int(b)]
                ] += 1
            assert sum(stats.values()) == 144
            grid[kind] = dict(stats)
        summary["paired_forks"] = grid
    return summary


def render():
    data = analyze()
    s = [
        "# At which decisions did the policies give up value?",
        "",
        "Exploratory diagnostic on the 96 unfiltered synthetic campaigns. The units are points on the final best-score scale. Smaller is better. These numbers condition on the same realized trajectories as the main score.",
        "",
        "| Policy | Results displayed | Round 1 | Round 2 | Round 3 | Round 4 | Total |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for name, rec in data["arms"].items():
        for mode, x in rec.items():
            s.append(
                "| "
                + labels[name]
                + " | "
                + ("Yes" if mode == "true" else "No")
                + " | "
                + " | ".join(f"{v:.3f}" for v in x["by_turn"] + [x["mean_loss"]])
                + " |"
            )
    s += [
        "",
        "For each decision, the evaluator takes all columns consistent with the true history and compares the best action with the model choice, assuming an optimal continuation for both. It then sums these conditional expected losses along the trajectory. The same fully informed reference is used in the hidden condition, even when the policy itself could not see those outcomes. Averaged over true columns, these losses telescope to the gap from the optimal adaptive policy. A single draw per world adds sampling variation. These estimates do not replace the primary paired comparison.",
    ]
    for key, c in data["loss_differences"].items():
        s += [
            "",
            key.replace("_", " ").capitalize()
            + f" with feedback, mean loss difference and approximate paired 95% interval {view(c)}.",
        ]
    if "paired_forks" in data:
        s += [
            "",
            "## Exclusive wins on the first action",
            "",
            "| Stratum | Planning only | Greedy only | Both right | Both wrong |",
            "|---|---:|---:|---:|---:|",
        ]
        for key, c in data["paired_forks"].items():
            s += [
                "| "
                + key
                + " | "
                + " | ".join(
                    str(c.get(k, 0))
                    for k in ["plan_only", "greedy_only", "both", "neither"]
                )
                + " |"
            ]
    write(OUT / "decision_audit.json", json.dumps(data, indent=2) + "\n")
    write(D / "decisions.md", "\n".join(s) + "\n")


if __name__ == "__main__":
    render()
