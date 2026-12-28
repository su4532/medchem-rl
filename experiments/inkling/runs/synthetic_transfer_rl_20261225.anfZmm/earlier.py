"""Separate retrospective stress test of the original four-turn planning adapter."""

from policy import *

old = D.parent / "synthetic_acquisition_20261225.M1ovW0"
past = D.parent / "research" / "2026-12-25-chem-transfer.8c7Vsm"
sys.path.insert(0, str(old))
import worlds as old_game
from dataset import encode as old_encode


def prompts():
    bank = read(past / "matched_pairs.json")
    assert len(bank) == 40
    originals = read(old / "worlds.json")["test"]
    for j, pair in enumerate(bank):
        w = originals[pair["index"]]["w"]
        assert w["table"] == pair["original"]
        ys = []
        for suffix, key in enumerate(("original", "recombined")):
            w2 = dict(w, table=pair[key])
            now, end, n = old_game.solve(w2)
            assert list(end) == pair["q_sums"][suffix]
            assert list(old_game.fixed(w2)) == [
                max(pair["schedule_sums"][:8]),
                max(pair["schedule_sums"][8:]),
            ]
            ys.append(old_game.winner(end))
            txt = old_game.prompt(w2, [])
            tokens, opts = old_encode(txt)
            assert tokens == inp(txt) + T["prefix"]
            assert [R.tokenizer.decode([u]) for u in opts] == ["A", "B"]
            yield (
                j,
                key,
                dict(
                    text=txt, tokens=inp(txt) + T["prefix"], options=opts, menu=[0, 1]
                ),
                dict(index=pair["index"], target=ys[-1], q=list(end)),
            )
        assert sorted(ys) == [0, 1]


def compute():
    prior = read(old / "results/eval/plan/fork.json")
    rows = []
    deltas = []
    for i, t, b, r in prompts():
        z = read(f"earlier/{i:02d}-{t}.json.gz")
        assert z["input"] == b
        probs = soft(z["output"]["lp"])
        k = r["index"]
        response = int(probs.argmax())
        assert abs(probs[0] - probs[1]) > 1.0e-10
        if t == "original":
            deltas.extend(abs(np.array(z["output"]["lp"]) - prior["logps"][k]))
            assert response == prior["choices"][k]
            rows.append({})
        rows[-1][t] = dict(
            **r,
            choice=response,
            correct=response == r["target"],
            p_right=probs[r["target"]],
        )
    stats = dict(
        n=len(rows),
        originals=sum(r["original"]["correct"] for r in rows),
        recombined=sum(r["recombined"]["correct"] for r in rows),
        both=sum(all(k["correct"] for k in r.values()) for r in rows),
        flips=sum(r["original"]["choice"] != r["recombined"]["choice"] for r in rows),
        max_abs_prior_logprob_diff=float(max(deltas)),
        avg_targeted_probability_change=float(
            np.mean(
                [
                    r["recombined"]["p_right"] + r["original"]["p_right"] - 1
                    for r in rows
                ]
            )
        ),
    )
    write("earlier/summary.json", dict(stats=stats, rows=rows))
    log("earlier_stress", **stats)


def run():
    guard = lock("earlier")
    prev = read(old / "results/plan/resume.json")
    sampler = prev["sampler"]
    assert (
        prev["step"] == 16 and read(old / "results/plan.json")["config"]["base"] == FREE
    )
    pin(
        "earlier/spec.json",
        dict(
            snapshot=sampler,
            source=digest(old / "worlds.py"),
            matches=digest(past / "matched_pairs.json"),
            file=digest("earlier.py"),
        ),
    )
    log("earlier_check", access=check())
    s = tinker.ServiceClient(
        display_name="Earlier pilot | matched counterfactuals",
        user_metadata={"experiment": D.name},
    )
    try:
        sc = s.create_sampling_client(model_path=sampler, base_model=FREE).result(
            timeout=500
        )
        queue = []
        for i, t, b, _ in prompts():
            out = Path(f"earlier/{i:02d}-{t}.json.gz")
            if out.exists():
                continue
            queue.append((run_request(sc, b), b, out))
        for f, b, out in queue:
            write(out, dict(input=b, output=finish_request(f, b)))
        compute()
    except BaseException:
        s.close("errored").result(timeout=60)
        raise
    else:
        s.close("success").result(timeout=80)


if __name__ == "__main__":
    run()
