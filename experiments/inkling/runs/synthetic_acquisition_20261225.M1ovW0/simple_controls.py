"""Post-design diagnostic. No fitting. Uniform tie breaking analytically averaged."""

from collections import Counter, defaultdict
from statistics import mean
from math import log2
import json
from pathlib import Path
from worlds import solve, fixed, winner

D = Path(__file__).resolve().parent
data = json.loads((D / "worlds.json").read_text())


def entropy(row):
    return -sum((n / len(row)) * log2(n / len(row)) for n in Counter(row).values())


def value(pair, target):
    dec = winner(pair)
    return 0.5 if dec is None else int(target == dec)


def controls(r):
    z = r["w"]
    now, end, n = solve(z)
    rows = z["table"][:2]
    # Compare the first test against a fixed schedule, and a teacher allowed
    # to use the first observation but ignoring tests three and four.
    horizon = []
    for row in rows:
        horizon.append(
            sum(
                max(
                    sum(max(2, y, a) for y, a in zip(row, later) if y == outcome)
                    for later in z["table"][2:4]
                )
                for outcome in set(row)
            )
        )
    return {
        k: value(v, winner(end))
        for k, v in {
            "Greedy": [a / n for a in now],
            "Highest information gain": [entropy(row) for row in rows],
            "Best fixed schedule": fixed(z),
            "Two-round planner": horizon,
            "Four-round planner": end,
        }.items()
    }


d = defaultdict(lambda: defaultdict(list))
for row in data["test"]:
    for name, v in controls(row).items():
        for k in ["all", row["stratum"]]:
            d[name][k].append(v)
txt = [
    "# Simple first-choice controls",
    "",
    "These calculations use the public hypothetical scores on the 288 three-way challenge worlds. They were added as diagnostics after the experiment design was locked. Ties split credit equally. The balanced challenge is deliberately difficult for greedy, so a policy can look good here without raising the ordinary campaign score.",
    "",
    "| Rule | Accuracy | Probe cases | Agreement cases |",
    "|---|---:|---:|---:|",
]
for name, sub in d.items():
    txt.append(
        "| "
        + name
        + " | "
        + " | ".join(f"{100 * mean(sub[k]):.2f}%" for k in ["all", "probe", "agree"])
        + " |"
    )
txt += [
    "",
    "Information gain is the entropy of the first revealed digit. A high score here can come from a preference for variable outcomes. The two-round rule plans over just the first two rounds. The fixed schedule picks all four tests without any feedback. The four-round planner is the answer key. These numbers measure agreement with the teacher on one decision.",
]
(D / "controls.md").write_text("\n".join(txt) + "\n")
print("\n".join(txt[4:11]))
