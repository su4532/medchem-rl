"""Plot the matched 10% validation screen from saved rollout results."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("evaluations", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()

arms = []
for phase in ("base-validation", "group-008"):
    records = [json.loads(f.read_text()) for f in
               (args.evaluations / phase).glob("*/*/result.json")]
    indexed = {(r["environment_id"], r["seed"]): r["elite_recall_percent"] for r in records}
    assert len(indexed) == len(records) == 20
    arms.append(indexed)
assert arms[0].keys() == arms[1].keys()
campaigns = sorted({key[0] for key in arms[0]})
seeds = sorted({key[1] for key in arms[0]})
assert len(campaigns) == 10 and len(seeds) == 2
data = np.array([[[arm[c, s] for s in seeds] for c in campaigns] for arm in arms])
means = data.mean(axis=(1, 2))
per_seed = data.mean(axis=1)
deltas = (data[1] - data[0]).mean(axis=1)
order = np.argsort(deltas)
colors = ["#64748b", "#0f766e"]

fig, (left, right) = plt.subplots(1, 2, figsize=(11, 5.25), layout="constrained",
                                  gridspec_kw={"width_ratios": [1, 1.35]})
fig.suptitle("Reward scaling led the 10% validation screen", fontsize=17, fontweight="bold")
bars = left.bar([0, 1], means, width=.57, color=colors, alpha=.9)
left.bar_label(bars, labels=[f"{v:.2f}%" for v in means], padding=4, fontweight="bold")
for j in range(2):
    left.plot([-.08 + .16*j, .92 + .16*j], per_seed[:, j], "o--",
              color="#192534", alpha=.72, label=f"Rollout seed {j+1}",
              marker=["o", "D"][j], markersize=5)
left.set_xticks([0, 1], ["Untrained\nInkling", "Reward-scaled\nInkling"])
left.set(ylabel="Mean elite recall (%)", title="Matched checkpoint comparison",
         ylim=(0, max(32, per_seed.max() + 6)))
left.legend(loc="upper left", frameon=False, fontsize=8)
right.barh(range(10), deltas[order],
           color=[colors[1] if v > 0 else "#b05245" for v in deltas[order]])
right.axvline(0, color="#374151", lw=1)
right.set_yticks(range(10), [f"Campaign {j+1}" for j in order])
right.set(title="Where recall changed", xlabel="Trained minus untrained (percentage points)")
for ax, axis in ((left, "y"), (right, "x")):
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis=axis, alpha=.18)
fig.supxlabel(f"Average gain +{means[1]-means[0]:.2f} pp · 10 campaigns × 2 rollout seeds · "
              "checkpoint after 8 training campaigns", fontsize=10)
fig.savefig(args.output, dpi=180, facecolor="white")
print("Recall by seed, untrained then trained:", per_seed.tolist())
print("Per-campaign gains (pp):", deltas.tolist())
