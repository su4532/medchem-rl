"""Procedural hypothesis tables. Exact finite-horizon teacher, no real data."""

from itertools import product
from functools import lru_cache
from random import Random
from collections import Counter
from statistics import mean
from pathlib import Path
import hashlib
import json

HERE = Path(__file__).resolve().parent
ALL = list(product(range(3), repeat=3))


def dump(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha(x):
    return hashlib.sha256(dump(x).encode()).hexdigest()


def world(rng, three=False, n=8):
    # 4 fixed rounds, each with 2 previously unseen triples. The same hidden
    # column generates all observations. A score below 3 never improves the seed.
    triples = rng.sample(ALL, 8)
    abc = rng.sample("DFGHJKLMNPRTVXZ", 9)
    labels = ["".join(abc[3 * j + x] for j, x in enumerate(t)) for t in triples]
    table = [[] for t in triples]
    pair_weight = rng.choice([0.45, 0.8, 1.2])
    noise = rng.choice([0.0, 0.25, 0.55])
    # Shared terms make alternatives locally similar. Scenario-specific terms
    # create uncertainty. Every score is fixed once when the world is drawn.
    shared = [rng.gauss(0, 0.75) for _ in range(9)]
    # A coarse, fixed nonlinear observation scale per option. Offer more
    # upside later, but retain overlap between stages. No option depends on
    # a prior action. Cap early score resolution so it cannot identify all 8 worlds.
    ranges = []
    for i in range(8):
        t = i // 2
        lo = rng.randint(0, 2 + t // 2)
        hi = rng.randint(3 + t, min(9, 6 + t))
        if t == 3:
            hi = rng.randint(7, 9)
        ranges.append((lo, hi))
    for _ in range(n):
        main = [s + rng.gauss(0, 0.85) for s in shared]
        pairs = [[rng.gauss(0, pair_weight) for _ in range(9)] for _ in range(3)]
        g = [rng.choice([-1, 1]) for _ in range(9)]
        h = rng.sample([-1, 0, 1], 3)
        for i, (a, b, c) in enumerate(triples):
            v = 3 + main[a] + main[3 + b] + main[6 + c]
            v += pairs[0][3 * a + b] + pairs[1][3 * a + c] + pairs[2][3 * b + c]
            if three:
                v += 2.8 * g[3 * a + b] * h[c]
            score = v + rng.gauss(0, noise)
            lo, hi = ranges[i]
            if i < 4:
                y = hi if score >= 3 else lo
            else:
                y = lo if score < 2 else hi if score >= 4 else (hi + lo) // 2
            table[i].append(y)
    # Do not sample a true column here. Filtering for a teaching opportunity
    # must never be conditional on the secret outcome.
    return dict(names=labels, table=table, three=three, scale=pair_weight, noise=noise)


def posterior(w, hist):
    assert len(hist) <= 4
    active = tuple(range(len(w["table"][0])))
    best = 2
    for i, (action, val) in enumerate(hist):
        if type(action) is not int or action not in (0, 1):
            raise ValueError("invalid action")
        active = tuple(j for j in active if w["table"][2 * i + action][j] == val)
        if not active:
            raise ValueError("impossible observation")
        best = max(best, val)
    return active, best


def step(w, hist, action, truth):
    if len(hist) >= 4 or type(action) is not int or action not in (0, 1):
        raise ValueError("exhausted or invalid")
    if truth not in posterior(w, hist)[0]:
        raise ValueError("inconsistent world")
    return hist + [(action, w["table"][2 * len(hist) + action][truth])]


def solve(w, hist=()):
    # Unnormalized sums over equally likely surviving scenarios. Exact integers
    # avoid unstable tie breaking, including when observations merge cells.
    cols, best = posterior(w, hist)
    t = len(hist)
    assert t < 4
    tab = w["table"]

    @lru_cache(None)
    def rec(t, alive, b):
        if t == 4:
            return (b * len(alive),) * 2
        vals = []
        for a in (0, 1):
            groups = {}
            for j in alive:
                groups.setdefault(tab[2 * t + a][j], []).append(j)
            vals.append(
                sum(max(rec(t + 1, tuple(g), max(b, v))) for v, g in groups.items())
            )
        return tuple(vals)

    now = tuple(sum(max(best, tab[2 * t + a][j]) for j in cols) for a in (0, 1))
    end = rec(t, cols, best)
    rec.cache_clear()
    return now, end, len(cols)


def fixed(w, hist=()):
    cols, best = posterior(w, hist)
    t = len(hist)

    def val(acts):
        return sum(
            max([best] + [w["table"][2 * i + a][j] for i, a in enumerate(acts, t)])
            for j in cols
        )

    return tuple(
        max(val((a,) + s) for s in product((0, 1), repeat=3 - t)) for a in (0, 1)
    )


def winner(values, tie=None):
    return int(values[1] > values[0]) if values[0] != values[1] else tie


def prompt(w, hist):
    if len(hist) >= 4:
        raise ValueError("terminal")
    posterior(w, hist)
    lines = [
        "Choose one test in each of four rounds. Only the higher of your best result and the starting score 2 counts. Maximize its expected value after round 4.",
        "Each column is an equally likely possible world. One hidden column stays fixed throughout. Rows predict test results under each possibility. A test reveals its digit. Use earlier results to rule out columns. Within each round you must choose A or B and give up the other option.",
        "Round   Test   Scores by possible world",
    ]
    for i, (name, row) in enumerate(zip(w["names"], w["table"])):
        lines.append(f"{i // 2 + 1}{'AB'[i % 2]} {name}  " + " ".join(map(str, row)))
    seen = (
        ", ".join(f"{i + 1}{'AB'[a]} scored {v}" for i, (a, v) in enumerate(hist))
        or "none"
    )
    lines.append(
        f"Observed results {seen}. Round {len(hist) + 1} now. {4 - len(hist)} tests left, including this one. Reply with just A or B."
    )
    return "\n".join(lines)


def type_of(w):
    now, end, n = solve(w)
    g, p = winner(now), winner(end)
    if g is None or p is None or abs(end[0] - end[1]) < 2:
        return None
    if g == p:
        return "agree"
    blind = fixed(w)
    return "probe" if blind[g] >= blind[p] and max(end) > max(blind) else "switch"


def generate():
    rng = Random(25122771)
    train = []
    test = []
    natural = []

    # Selection conditions use the public prior only. Balance answer positions
    # within each stratum via rejection sampling before drawing any truth.
    def balanced(dest, m, three, rng):
        left = Counter(
            {(kind, a): m // 4 for a in (0, 1) for kind in ("probe", "agree")}
        )
        draws = 0
        while sum(left.values()):
            w = world(rng, three)
            draws += 1
            kind = type_of(w)
            if not kind:
                continue
            k = kind, winner(solve(w)[1])
            if left[k]:
                left[k] -= 1
                dest.append(dict(w=w, truth=rng.randrange(8), stratum=kind))
            assert draws < 500000
        rng.shuffle(dest)
        return draws

    draws = balanced(train, 256, False, rng)
    draws_test = balanced(test, 288, True, Random(25122772))
    r = Random(25122773)
    for i in range(96):
        w = world(r, i >= 48)
        natural.append(dict(w=w, truth=r.randrange(8), stratum="natural"))
    return dict(train=train, test=test, natural=natural, screened=[draws, draws_test])


def trajectory(row, arm):
    w = row["w"]
    hist = []
    rec = []
    for t in range(4):
        now, end, n = solve(w, hist)
        values = end if arm == "plan" else now
        a = winner(values)
        # A tie receives a symmetric 50:50 soft target. Use a reproducible
        # fair choice for continuation of the teacher trajectory.
        chosen = winner(values, int(sha([w, hist])[:6], 16) % 2)
        rec.append(
            dict(history=hist, answer=a, chosen=chosen, now=now, end=end, possible=n)
        )
        hist = step(w, hist, chosen, row["truth"])
    return rec, posterior(w, hist)[1]


def expected_teacher(w, arm):
    # Exact evaluation over all hidden columns using public history only.
    def go(hist):
        cols, b = posterior(w, hist)
        if len(hist) == 4:
            return b * len(cols)
        values = solve(w, hist)[int(arm == "plan")]
        acts = [a for a, v in enumerate(values) if v == max(values)]
        return sum(
            sum(
                go(hist + [(a, y)])
                for y in set(w["table"][2 * len(hist) + a][j] for j in cols)
            )
            for a in acts
        ) / len(acts)

    return go([]) / len(w["table"][0])


def audit(data):
    ids = []
    summary = {"screened": data["screened"]}
    for split in ("train", "test", "natural"):
        rows = data[split]
        results = {}
        for arm in ("plan", "greedy"):
            traj = [trajectory(r, arm) for r in rows]
            counts = Counter(str(q["answer"]) for ts, _ in traj for q in ts)
            results[arm] = dict(
                counts=counts, mean_realized=mean(score for ts, score in traj)
            )
        ev = []
        for row in rows:
            w = row["w"]
            assert len(set(w["names"])) == 8
            assert len(w["table"]) == 8 and all(len(v) == 8 for v in w["table"])
            ids.append(sha(w["table"]))
            now, end, n = solve(w)
            assert max(end) >= max(fixed(w)) >= max(now)
            if split != "natural":
                assert type_of(w) == row["stratum"]
                assert w["three"] == (split == "test")
            ev.append((max(end) / n, expected_teacher(w, "greedy"), max(fixed(w)) / n))
        results["expected_best"] = {
            key: mean(x[i] for x in ev)
            for i, key in enumerate(("plan", "greedy", "fixed"))
        }
        results["n"] = len(rows)
        summary[split] = results
    assert len(ids) == len(set(ids))
    return summary


if __name__ == "__main__":
    d = generate()
    print("generated", d["screened"], flush=True)
    s = audit(d)
    for name, o in [("worlds.json", d), ("teacher.json", s)]:
        p = HERE / name
        if p.exists():
            assert json.loads(p.read_text()) == json.loads(dump(o))
        else:
            p.write_text(dump(o) + "\n")
    print(json.dumps(s, indent=2))
