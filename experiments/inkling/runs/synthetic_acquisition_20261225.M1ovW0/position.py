"""Post hoc check motivated by the untreated model preferring A. No model calls."""

from analyze import D, OUT, get, names, labels, write
from worlds import solve, winner
from math import exp
from statistics import mean
import json


def area(samples):
    positives = [m for m, y in samples if y == 1]
    negatives = [m for m, y in samples if y == 0]
    assert len(positives) == len(negatives)
    return mean(float(p > n) + 0.5 * (p == n) for p in positives for n in negatives)


def calc():
    test = get(D / "worlds.json")["test"]
    out = {}
    for name in names:
        folder = OUT / "eval" / name
        if not (folder / "done.json").is_file():
            continue
        logps = get(folder / "fork.json")["logps"]

        def summary(group):
            rows = [
                (b - a, winner(solve(r["w"])[1]))
                for r, (a, b) in zip(test, logps, strict=True)
                if group == "all" or group == r["stratum"]
            ]
            return dict(
                n=len(rows),
                auc=area(rows),
                pB=mean(1 / (1 + exp(-m)) for m, y in rows),
                logit_shift=mean(m for m, y in rows),
            )

        out[name] = {k: summary(k) for k in ("all", "agree", "probe")}
    return out


def report():
    rows = calc()
    s = [
        "# Does a preference for A conceal useful distinctions?",
        "",
        "Exploratory analysis added after observing that the untuned policy preferred A on nearly every first decision. This does not affect which model, test cases, checkpoints or answers are used.",
        "",
        "| Policy | B probability | Mean log odds B over A | AUROC | Probe AUROC | Agreement AUROC |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k, v in rows.items():
        a = v["all"]
        s.append(
            f"| {labels[k]} | {a['pB']:.3f} | {a['logit_shift']:+.3f} | {a['auc']:.3f} | {v['probe']['auc']:.3f} | {v['agree']['auc']:.3f} |"
        )
    s += [
        "",
        "For each first decision, normalize the model probabilities over A and B. AUROC is the chance that a random case where B is optimal gets a higher B log odds than an independent case where A is optimal, with half credit for ties. This measure is unaffected by a constant preference for one answer. A random ranking scores 0.5. A ranking can be useful while producing poor decisions when the model systematically favors one position. The prespecified test still uses the raw decisions.",
        "",
        "Check the [primary outcomes](RESULTS.md) and [simple controls](controls.md) separately.",
    ]
    write(OUT / "position.json", json.dumps(rows, indent=2) + "\n")
    write(D / "position.md", "\n".join(s) + "\n")


if __name__ == "__main__":
    report()
