"""Controls for the locked graph test, with no changes to the ability to reach nodes."""

from environment import *
from random import Random
import itertools


def run(w, seed, greedy):
    r = Random(seed)
    h = [w["first"]]
    adj = w["adj"]
    legal = set(adj[h[0]])
    top = {}

    def update(node):
        val = w["shown"][node]
        if not val.startswith("<"):
            for a in adj[node]:
                top[a] = max(top.get(a, -math.inf), float(val))

    update(h[0])
    while len(h) < w["budget"]:
        if not legal:
            raise ValueError("disconnected")
        if greedy:
            best = max(top.get(a, -math.inf) for a in legal)
            pool = [i for i in legal if top.get(i, -math.inf) == best]
        else:
            pool = legal
        a = r.choice(sorted(pool, key=w["ids"].__getitem__))
        h.append(a)
        legal.update(adj[a])
        legal.difference_update(h)
        update(a)
    return h


def swap(w, h):
    # Largest visible score difference with nonempty exclusive sets on both sides.
    F = legal(w, h)
    A = set(F)
    candidates = []

    def exact(i):
        return float(w["shown"][i])

    for u, v in itertools.combinations(
        [i for i in h[1:] if not w["shown"][i].startswith("<")], 2
    ):
        if exact(u) < exact(v):
            u, v = v, u
        if exact(u) == exact(v):
            continue
        lhs = set(w["adj"][u]) & A
        rhs = set(w["adj"][v]) & A
        if (lhs - rhs) and (rhs - lhs):
            candidates.append(
                (exact(u) - exact(v), u, v, sorted(lhs - rhs), sorted(rhs - lhs))
            )
    if candidates:
        gap, u, v, L, R = max(candidates, key=lambda x: x[0])
        return dict(name=w["name"], h=h, high=u, low=v, left=L, right=R, gap=gap)


def collect(data):
    rec = {}
    cases = []
    for i, t in enumerate(data["tests"]):
        w = data["worlds"][t]
        rec[t] = {}
        for k in ["random", "greedy"]:
            hits = []
            for j in range(256):
                h = run(w, 175881 + 1000 * i + j, k == "greedy")
                if j < 3:
                    pr = h[:1]
                    for a in h[1:]:
                        pr = apply(w, pr, a)
                hits.append(len(set(h) & set(w["elite"])))
            rec[t][k] = dict(
                repeats=len(hits),
                hits=hits,
                recall=float(np.mean(hits)) / len(w["elite"]),
            )
        if t in NAMES:
            h = run(w, 415999 + i, False)
            for m in (8, 12, 16):
                case = swap(w, h[:m])
                if case:
                    cases.append(case)
    return rec, cases


if __name__ == "__main__":
    data = json.load(gzip.open("worlds.json.gz"))
    out, cases = collect(data)
    for name, x in [("controls", out), ("swap-cases", cases)]:
        f = Path(name + ".json")
        if f.exists():
            assert json.loads(f.read_text()) == x
        else:
            f.write_text(json.dumps(x, indent=1) + "\n")
    print(len(cases), Counter(x["name"] for x in cases))
    print(
        "random and greedy",
        [
            (key, np.mean([out[k][key]["recall"] for k in NAMES]))
            for key in ["random", "greedy"]
        ],
    )
