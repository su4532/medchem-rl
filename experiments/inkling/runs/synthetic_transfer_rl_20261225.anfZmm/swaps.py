from policy import *


def prompts(data):
    for i, c in enumerate(read("swap-cases.json")):
        w = data["worlds"][c["name"]]
        h = c["h"]
        u, v = c["high"], c["low"]
        assert (
            u in h and v in h and w["values"][u] > w["values"][v] and h[0] not in (u, v)
        )
        shown = w["shown"].copy()
        shown[u], shown[v] = shown[v], shown[u]
        a = act_input(w, h, False)
        b = act_input(dict(w, shown=shown), h, False)
        assert a["menu"] == b["menu"] and a["options"] == b["options"]
        assert (
            len(
                [
                    1
                    for s, t in zip(a["text"].splitlines(), b["text"].splitlines())
                    if s != t
                ]
            )
            == 1
        )
        assert not set(c["left"]) & set(c["right"])
        yield i, c, a, b


def inspect(data, arm):
    rows = []
    for i, c, a, b in prompts(data):
        w = data["worlds"][c["name"]]
        m = a["menu"]
        p = []
        for tag, t in [("true", a), ("swap", b)]:
            x = read(Path("sensitivity") / arm / f"{i:02d}-{tag}.json.gz")
            assert x["input"] == t
            p.append(soft(x["output"]["lp"]))
        d = p[0] - p[1]

        def measure(S, x):
            return float(sum(q for node, q in zip(m, x) if node in S))

        rows.append(
            dict(
                name=c["name"],
                n=len(c["h"]),
                follows=(measure(c["left"], d) - measure(c["right"], d)) / 2,
                total_variation=float(abs(d).sum() / 2),
                elite_mass_change=measure(w["elite"], d),
                true_elite_mass=measure(w["elite"], p[0]),
                swapped_elite_mass=measure(w["elite"], p[1]),
            )
        )
    assert len(rows) == 24
    write(f"sensitivity/{arm}.json", rows)
    log(
        "sensitivity",
        arm=arm,
        **{
            k: float(np.mean([r[k] for r in rows]))
            for k in ["follows", "total_variation", "elite_mass_change"]
        },
    )


def main():
    arm = sys.argv[1]
    assert arm in ("parent", "trained")
    guard = lock("swap-" + arm)
    data = setup()
    model = None if arm == "parent" else read("resume.json")["sampler"]
    pin(
        f"sensitivity/plan-{arm}.json",
        dict(
            base=FREE,
            model=model,
            hashes={
                x: digest(x)
                for x in [
                    "SWAPS.md",
                    "swaps.py",
                    "swap-cases.json",
                    "controls.py",
                    "config.json",
                ]
            },
        ),
    )
    log("sensitivity_start", arm=arm, access=check())
    service = tinker.ServiceClient(
        display_name="Synthetic RL | fixed histories | " + arm,
        user_metadata={"experiment": D.name},
    )
    try:
        sc = service.create_sampling_client(base_model=FREE, model_path=model).result(
            timeout=500
        )
        pending = []
        for i, c, a, b in prompts(data):
            for tag, t in [("true", a), ("swap", b)]:
                p = Path("sensitivity") / arm / f"{i:02d}-{tag}.json.gz"
                if not p.exists():
                    pending.append((run_request(sc, t), t, p))
        for f, t, p in pending:
            write(p, dict(input=t, output=finish_request(f, t)))
        inspect(data, arm)
    except BaseException:
        service.close("errored").result(timeout=60)
        raise
    else:
        service.close("success").result(timeout=90)


if __name__ == "__main__":
    main()
