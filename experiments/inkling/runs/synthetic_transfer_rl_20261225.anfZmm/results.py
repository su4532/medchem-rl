"""Summarize paired trials. All probability and recall vectors use fractions internally."""

import json, math, csv, itertools, gzip, statistics
import numpy as np
from pathlib import Path
from environment import NAMES, TEST, digest

D = Path(__file__).resolve().parent


def get(key):
    f = D / key
    with gzip.open(f, "rt") if f.suffix == ".gz" else open(f) as src:
        return json.load(src)


def avg(x):
    return sum(x) / len(x)


def interval(x):
    # Student 0.975 quantile, df=7 or 5. One matched seed set per target.
    n = len(x)
    mean = avg(x)
    hw = statistics.stdev(x) * {8: 2.3646242516, 6: 2.5705818356}[n] / math.sqrt(n)
    return dict(
        mean=mean,
        lo=mean - hw,
        hi=mean + hw,
        loo=[(sum(x) - u) / (n - 1) for u in x],
        win=sum(v > 1e-8 for v in x),
        tie=sum(abs(v) <= 1e-8 for v in x),
        loss=sum(v < -1.0e-8 for v in x),
    )


def fmt(v):
    return f"{100 * v:.1f}%"


def ci(u):
    return f"{100 * u['mean']:+.1f} [{100 * u['lo']:+.1f}, {100 * u['hi']:+.1f}]"


def measure(data, trained):
    controls = get("controls.json")
    scores = {}
    for arm in ["parent", "trained"] if trained else ["parent"]:
        assert get(f"verified/{arm}.json")["paths_sha"] == digest(
            D / arm / "paths.json"
        )
        scores[arm] = {(q["name"], q["mask"]): q for q in get(arm + "/paths.json")}
    table = []
    for t in data["tests"]:
        w = data["worlds"][t]
        c = controls[t]
        r = dict(
            target=t,
            group="chemistry" if t in NAMES else t.split("-")[0],
            pool=len(w["values"]),
            budget=w["budget"],
            elites=len(w["elite"]),
            random=c["random"]["recall"],
            greedy=c["greedy"]["recall"],
        )
        for a, s in scores.items():
            for mask, key in [(False, a), (True, a + "_masked")]:
                row = s[(t, mask)]
                r[key + "_n"] = row["recovered"]
                r[key] = row["recall"]
                assert (
                    row["elite_count"] == r["elites"] and row["budget"] == r["budget"]
                )
            r[a + "_effect"] = r[a] - r[a + "_masked"]
        if trained:
            r["gain"] = r["trained"] - r["parent"]
            r["masked_gain"] = r["trained_masked"] - r["parent_masked"]
            r["interaction"] = r["trained_effect"] - r["parent_effect"]
            assert abs(r["gain"] - r["masked_gain"] - r["interaction"]) < 1.0e-9
        table.append(r)
    groups = {}
    for group in ["chemistry"] + TEST:
        sample = [r for r in table if r["group"] == group]
        keys = ["parent", "parent_masked", "parent_effect", "random", "greedy"]
        if trained:
            keys += [
                "trained",
                "trained_masked",
                "trained_effect",
                "gain",
                "masked_gain",
                "interaction",
            ]
        groups[group] = {k: interval([x[k] for x in sample]) for k in keys}
    return groups, table


def swaps():
    tab = {}
    keys = [
        "follows",
        "total_variation",
        "true_elite_mass",
        "swapped_elite_mass",
        "elite_mass_change",
    ]
    for arm in ["parent", "trained"]:
        rr = get(f"sensitivity/{arm}.json")
        tab[arm] = {
            t: {k: avg([x[k] for x in rr if x["name"] == t]) for k in keys}
            for t in NAMES
        }
    return dict(
        by_target=tab,
        summary={
            k: dict(
                parent=avg([tab["parent"][t][k] for t in NAMES]),
                trained=avg([tab["trained"][t][k] for t in NAMES]),
                change=interval(
                    [tab["trained"][t][k] - tab["parent"][t][k] for t in NAMES]
                ),
            )
            for k in keys
        },
    )


def save():
    data = get("worlds.json.gz")
    final = (D / "verified/trained.json").exists()
    groups, table = measure(data, final)
    if not final:
        print(
            "Parent only",
            groups["chemistry"]["parent"],
            groups["chemistry"]["parent_effect"],
        )
        return
    resume = get("resume.json")
    assert len(resume["steps"]) == 6 and resume["sampler"] and resume["training"]
    checked = [get(f"verified/training-{k}.json") for k in range(1, 7)]
    earlier = get("earlier/summary.json")["stats"]
    sensitivity = swaps()
    controls = sensitivity["summary"]
    results = dict(
        groups=groups,
        environments=table,
        swaps=sensitivity,
        earlier=earlier,
        training=checked,
    )
    (D / "summary.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )
    with open(D / "per-target.csv", "w") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    chem = groups["chemistry"]
    gap = chem["gain"]
    fb = chem["interaction"]
    lines = [
        "# Synthetic training and real elite recall",
        "",
        f"On eight held-out assay graphs, the parent recovered **{fmt(chem['parent']['mean'])}** of elites and the trained model recovered **{fmt(chem['trained']['mean'])}**. The average paired change was **{ci(gap)} percentage points** at 20% of each pool, rounded down, including one starting measurement. Training improved {gap['win']} targets, tied on {gap['tie']} and lost on {gap['loss']}. Leaving out one target at a time gives changes from {100 * min(gap['loo']):+.1f} to {100 * max(gap['loo']):+.1f} points.",
        "",
        "## How much did each model benefit from feedback?",
        "",
        "| Graph policy | New scores visible | New scores withheld | Difference in points [95% interval] |",
        "|---|---:|---:|---:|",
    ]
    for arm in ["parent", "trained"]:
        lines.append(
            f"| {arm.capitalize()} | {fmt(chem[arm]['mean'])} | {fmt(chem[arm + '_masked']['mean'])} | {ci(chem[arm + '_effect'])} |"
        )
    lines += [
        "",
        f"The difference between these feedback effects was **{ci(fb)} points**. Withholding hides only scores after the starting compound. It can change later choices and histories. A difference may also reflect a model reacting badly to missing scores. It cannot by itself establish that training caused better information use.",
        "",
        f"Across 256 simulations of each cheap reference policy per target, selecting a uniform legal candidate recovered {fmt(chem['random']['mean'])} on average. Choosing a neighbor of the highest exact visible score with a legal neighbor, breaking ties uniformly, recovered {fmt(chem['greedy']['mean'])}. The LLM estimates each use one matched draw per target and condition.",
        "",
        "## Measured assay breakdown",
        "",
        "Cells show measured elite count divided by the number of elites in the entire target. All eight starts had zero elites. Every policy exhausted the budget. Macro results weight each target equally.",
        "",
        "| Target | Budget / pool | Parent | Trained | Change (pp) | Parent masked | Trained masked |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for x in table:
        if x["group"] != "chemistry":
            continue

        def val(k):
            return f"{x[k + '_n']}/{x['elites']} ({fmt(x[k])})"

        lines.append(
            f"| {x['target']} | {x['budget']}/{x['pool']} | {val('parent')} | {val('trained')} | {x['gain'] * 100:+.1f} | {val('parent_masked')} | {val('trained_masked')} |"
        )
    lines += [
        "",
        "Intervals use paired Student t calculations over targets, or over worlds within each synthetic family. With eight targets, one training seed and one rollout per condition, these descriptive intervals are unstable. They do not measure retraining variability. No correction for multiple exploratory outcomes. The eight targets were previously used by the project. No real targets, labels or synthetic evaluation families entered these six policy updates.",
        "",
        "## Matched histories",
        "",
        "We swapped only two already measured values in each of 24 fixed prefixes while keeping the legal choices identical. The first row below is the mean change in probability of selecting a neighbor exclusive to one side when that side receives the higher measurement, averaged over both sides. The second measures how far the entire distribution moved. The last measures immediate probability of a true elite under real minus altered inputs. A larger reaction can be harmful.",
        "",
        "| Probability comparison | Parent | Trained | Change (pp) [95% interval] |",
        "|---|---:|---:|---:|",
    ]
    for key, name in [
        ("follows", "Move toward higher score"),
        ("total_variation", "Total variation"),
        ("elite_mass_change", "Real minus swapped elite probability"),
    ]:
        row = controls[key]
        lines.append(
            f"| {name} | {row['parent'] * 100:+.2f}% | {row['trained'] * 100:+.2f}% | {ci(row['change'])} |"
        )
    lines += [
        "",
        "## Held-out synthetic families",
        "",
        "Each group has six new worlds with a grid topology absent from training. The budget is 21 of 105, including the starting point. The null family uses independent scores. Even an optimal policy has 20% expected recall there over randomly drawn worlds.",
        "",
        "| Family | Parent | Trained | Change (pp) [95% interval] | Parent masked | Trained masked |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for g in TEST:
        v = groups[g]
        lines.append(
            f"| {g} | {fmt(v['parent']['mean'])} | {fmt(v['trained']['mean'])} | {ci(v['gain'])} | {fmt(v['parent_masked']['mean'])} | {fmt(v['trained_masked']['mean'])} |"
        )
    lines += [
        "",
        "## Separate check of the earlier planning model",
        "",
        f"The earlier four-round supervised model changed its first choice on **{earlier['flips']} of 40** matched pairs and solved **both versions on {earlier['both']} of 40**. Its decisions were correct on {earlier['originals']} originals and {earlier['recombined']} altered tables. The original log probabilities replayed to maximum absolute error {earlier['max_abs_prior_logprob_diff']:.4g}. Each pair preserves the first two options and the expected payoff of every precommitted schedule. The optimal first decision reverses because the first result predicts different futures. These were selected reversals, including small margins. They are distinct from the new RL run. The result shows weak sensitivity to that intervention and does not identify an internal strategy.",
        "",
        "## Execution",
        "",
        f"Six on-policy updates, 96 trajectories, {sum(q['actions'] for q in checked):,} synthetic decisions and {sum(q['active'] for q in checked):,} nonzero training examples. Every gradient and action was replayed. The largest total variation between training and sampling action probabilities was {max(q['observed_max_tv'] for q in checked):.5g}. Every measured graph result was checked against the project scorer.",
        "",
        "[Design](DESIGN.md) · [Per-environment values](per-target.csv) · [Numerical results](summary.json) · [Swap test](SWAPS.md) · [Evidence and replication](README.md)",
    ]
    (D / "RESULTS.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:14]))


if __name__ == "__main__":
    save()
