"""Paired outcomes from saved test decisions. No Tinker requests."""

from pathlib import Path
from statistics import mean, stdev
import math
import random
import json
import os
import worlds as w

D = Path(__file__).resolve().parent
OUT = D / "results"
names = ["base", "plan", "greedy"]
labels = dict(base="Untuned", plan="Planning SFT", greedy="Greedy SFT")


def get(p):
    return json.loads(p.read_text())


def write(p, s):
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(s)
    os.replace(tmp, p)


def ci_delta(a, b, scale=1):
    d = [scale * (x - y) for x, y in zip(a, b, strict=True)]
    m = mean(d)
    half = 1.96 * stdev(d) / math.sqrt(len(d))
    return dict(n=len(d), delta=m, approx95=[m - half, m + half])


def exact(wins, losses):
    n = wins + losses
    return sum(math.comb(n, z) for z in range(wins, n + 1)) / 2**n


def validate(path):
    dat = get(path)
    rng = random.Random("choose-" + path.stem)
    pred = [w.winner(pair, rng.randrange(2)) for pair in dat["logps"]]
    assert pred == dat["choices"]
    return pred


def view(c):
    lo, hi = c["approx95"]
    return f"{c['delta']:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def collect():
    dataset = get(D / "worlds.json")
    test = dataset["test"]
    natural = dataset["natural"]
    splits = {
        "all": list(range(288)),
        "probe": [i for i, r in enumerate(test) if r["stratum"] == "probe"],
        "agree": [i for i, r in enumerate(test) if r["stratum"] == "agree"],
    }
    assert len(splits["probe"]) == len(splits["agree"]) == 144
    for group in splits.values():
        assert sum(w.winner(w.solve(test[i]["w"])[1]) for i in group) == len(group) // 2
    data = {}
    bits = {}
    scores = {}
    for name in names:
        folder = OUT / "eval" / name
        if not (folder / "done.json").exists():
            continue
        fork = get(folder / "fork.json")
        assert w.sha([w.prompt(r["w"], []) for r in test]) == fork["input"]
        choices = validate(folder / "fork.json")
        assert len(choices) == 288
        obs = []
        for a, r, lp in zip(choices, test, fork["logps"], strict=True):
            now, end, n = w.solve(r["w"])
            right = w.winner(end)
            obs.append(
                (
                    int(a == right),
                    (max(end) - end[a]) / n,
                    1 / (1 + math.exp(lp[1 - right] - lp[right])),
                    a,
                )
            )
        bits[name] = [x[0] for x in obs]
        f = {}
        for group, indices in splits.items():
            cols = list(zip(*(obs[i] for i in indices)))
            f[group] = dict(
                n=len(indices),
                correct=sum(cols[0]),
                accuracy=100 * mean(cols[0]),
                expected_regret=mean(cols[1]),
                mean_p_correct=mean(cols[2]),
                pct_B=mean(cols[3]) * 100,
            )
        scores[name] = {}
        for mode in ["true", "hidden"]:
            h = [[] for x in natural]
            for t in range(4):
                tag = "natural-0" if not t else mode + "-" + str(t)
                acts = validate(folder / (tag + ".json"))
                h = [
                    w.step(x["w"], hist, a, x["truth"])
                    for x, hist, a in zip(natural, h, acts, strict=True)
                ]
            assert w.dump(h) == w.dump(get(folder / (mode + "-episodes.json")))
            scores[name][mode] = [
                w.posterior(r["w"], hist)[1] for r, hist in zip(natural, h, strict=True)
            ]
        s = scores[name]
        m = {key: mean(vals) for key, vals in s.items()}
        m.update(
            by_family={
                k: {key: mean(vals[sl]) for key, vals in s.items()}
                for k, sl in [("pair", slice(48)), ("triple", slice(48, None))]
            },
            feedback=ci_delta(s["true"], s["hidden"]),
        )
        data[name] = {"fork": f, "campaign": m}
    comps = {}
    for a, b in [("plan", "greedy"), ("plan", "base"), ("greedy", "base")]:
        if a not in data or b not in data:
            continue
        win = sum(x > y for x, y in zip(bits[a], bits[b]))
        loss = sum(x < y for x, y in zip(bits[a], bits[b]))

        def feedback(name):
            return [v - u for v, u in zip(scores[name]["true"], scores[name]["hidden"])]

        comps[a + "_vs_" + b] = dict(
            correct_only_first=win,
            correct_only_second=loss,
            accuracy_pp=ci_delta(bits[a], bits[b], 100),
            terminal=ci_delta(scores[a]["true"], scores[b]["true"]),
            feedback_interaction=ci_delta(feedback(a), feedback(b)),
        )
        if (a, b) == ("plan", "greedy"):
            comps["plan_vs_greedy"]["mcnemar_one_sided"] = exact(win, loss)
    return dict(models=data, comparisons=comps)


def render(report):
    data = report["models"]
    cmp = report["comparisons"]
    final = len(data) == 3
    s = [
        "# Synthetic acquisition · " + ("Results" if final else "Partial results"),
        "",
        "Each adapter gets identical prompts and 591 supervised choices over 256 worlds. The primary test uses 288 first decisions in unseen worlds with an extra three-way term. The probe and agreement subsets have 144 each. Chance accuracy on either subset is 50%.",
        "",
        "| Policy | Correct | Accuracy | Probes | Agreement | Chose B | Expected loss in final score from first pick |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in data:
        f = data[name]["fork"]
        a = f["all"]
        s.append(
            f"| {labels[name]} | {a['correct']} / 288 | {a['accuracy']:.1f}% | {f['probe']['accuracy']:.1f}% | {f['agree']['accuracy']:.1f}% | {a['pct_B']:.1f}% | {a['expected_regret']:.3f} |"
        )
    if final:
        p = cmp["plan_vs_greedy"]
        s.extend(
            [
                "",
                f"Planning minus greedy accuracy was **{view(p['accuracy_pp'])} percentage points**. On discordant decisions, only planning was correct in {p['correct_only_first']} cases and only greedy in {p['correct_only_second']}. The one-sided exact McNemar p-value is {p['mcnemar_one_sided']:.5g}. "
                + (
                    "This clears the predeclared 5% threshold."
                    if p["mcnemar_one_sided"] < 0.05
                    else "This does not clear the predeclared 5% threshold."
                ),
            ]
        )
    s.extend(
        [
            "",
            "## Four-round campaigns",
            "",
            "96 independent unfiltered synthetic worlds, 48 per family. The score is the highest of four observed results and a seed of 2, up to 9. Values below report one realized hidden column per world.",
            "",
            "| Policy | True feedback | Pair family | Three-way family | Withheld feedback | True minus withheld |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for name in data:
        m = data[name]["campaign"]
        f = m["by_family"]
        s.append(
            f"| {labels[name]} | {m['true']:.3f} | {f['pair']['true']:.3f} | {f['triple']['true']:.3f} | {m['hidden']:.3f} | {view(m['feedback'])} |"
        )
    if final:
        s.extend(
            [
                "",
                f"Planning minus greedy with feedback was {view(p['terminal'])}. The difference between their respective gains from feedback was {view(p['feedback_interaction'])}. Planning minus base with feedback was {view(cmp['plan_vs_base']['terminal'])}.",
            ]
        )
    s.extend(
        [
            "",
            "Brackets are approximate paired 95% intervals using variation across independently generated worlds. This conditions on the trained adapters. The primary result uses an exact one-sided test. Other contrasts are exploratory. Accuracy on deliberately balanced first decisions and realized campaign gains are different outcomes. These artificial tables provide explicit prior predictions and two legal actions. No estimate here establishes transfer to MINOS or elite recall.",
            "",
            "[Design](README.md) · [Numerical results](results/summary.json) · [Progress](progress.md)",
        ]
    )
    return "\n".join(s) + "\n"


if __name__ == "__main__":
    result = collect()
    print(json.dumps(result, indent=2))
    if result["models"]:
        write(OUT / "summary.json", json.dumps(result, indent=2) + "\n")
        write(D / "RESULTS.md", render(result))
