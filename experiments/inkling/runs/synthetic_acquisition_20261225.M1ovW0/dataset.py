from pathlib import Path
import json
import hashlib
from random import Random
from collections import Counter
from functools import lru_cache
import tinker
from tml_renderers import chat, renderers
from tml_renderers.tinker import (
    token_spans_to_tinker_model_input,
    training_example_to_tinker_model_input_and_weights,
)
import worlds as w

D = Path(__file__).resolve().parent
RAW = json.loads((D / "worlds.json").read_text())
R = renderers.Inkling2(effort=0.0)


def filehash(p):
    return hashlib.sha256((D / p).read_bytes()).hexdigest()


@lru_cache(maxsize=4096)
def encode(text):
    # Predict only the single answer token, using the native assistant prefix.
    messages = [dict(role="user", content=text)]
    spans, _ = R.render_for_completion(
        chat.MessageList.from_openai_chat_dicts(messages)
    )
    ids = token_spans_to_tinker_model_input(spans).to_ints()
    assert text in R.tokenizer.decode(ids)
    seq = []
    for answer in "AB":
        (ex,) = R.render_for_sft(
            chat.MessageList.from_openai_chat_dicts(
                messages + [dict(role="assistant", content=answer)]
            )
        )
        inp, weights = training_example_to_tinker_model_input_and_weights(ex)
        toks = inp.to_ints()
        assert toks[: len(ids)] == ids and not any(weights[: len(ids)])
        assert all(x == 1 for x in weights[len(ids) :])
        assert (
            R.tokenizer.decode(toks[len(ids) :])
            == "<|message_model|><|content_text|>"
            + answer
            + "<|end_message|><|content_model_end_sampling|>"
        )
        seq.append(toks)
    (pos,) = [i for i, (a, b) in enumerate(zip(*seq, strict=True)) if a != b]
    assert pos == len(ids) + 2 and pos < 65536
    assert [R.tokenizer.decode([s[pos]]) for s in seq] == list("AB")
    return seq[0][:pos], [s[pos] for s in seq]


def datum(text, a):
    tokens, opts = encode(text)
    assert type(a) is int and a in (0, 1)
    d = tinker.Datum(
        model_input=tinker.ModelInput.from_ints(tokens),
        loss_fn_inputs={
            "target_tokens": tokens[1:] + [opts[a]],
            "weights": [0.0] * (len(tokens) - 1) + [1.0],
        },
    )
    assert sum(d.loss_fn_inputs["weights"].tolist()) == 1.0
    return d


def examples():
    # Paired, common behavior trajectories. Conditioning depends on observations only.
    rows = []
    rng = Random(178521)
    behavior = ["plan"] * 128 + ["greedy"] * 128
    rng.shuffle(behavior)
    for i, x in enumerate(RAW["train"]):
        traj, _ = w.trajectory(x, behavior[i])
        for t, d in enumerate(traj):
            a, b = w.winner(d["now"]), w.winner(d["end"])
            rows.append(
                dict(
                    i=i,
                    turn=t,
                    behavior=behavior[i],
                    history=d["history"],
                    greedy=a,
                    plan=b,
                    text=w.prompt(x["w"], d["history"]),
                    active=a is not None and b is not None,
                )
            )
    return rows


def training():
    rows = [e for e in examples() if e["active"]]
    Random(528062).shuffle(rows)
    return [rows[i * len(rows) // 16 : (i + 1) * len(rows) // 16] for i in range(16)]


def independent(tab, remaining, round_id, incumbent):
    # Alternative solver. Sum the per-observation optimum recursively after
    # separately enumerating all observations from zero to nine.
    ans = []
    for a in range(2):
        scores = tab[round_id * 2 + a]
        total = 0
        for y in range(10):
            ix = [i for i in remaining if scores[i] == y]
            if ix:
                total += (
                    max(independent(tab, ix, round_id + 1, max(y, incumbent)))
                    if round_id < 3
                    else len(ix) * max(y, incumbent)
                )
        ans.append(total)
    return tuple(ans)


def check():
    assert __debug__
    rows = examples()
    assert len(rows) == 1024
    assert (
        len(
            set(
                w.sha(r["w"]["table"])
                for split in ["train", "test", "natural"]
                for r in RAW[split]
            )
        )
        == 640
    )
    for split in ("train", "test", "natural"):
        for r in RAW[split]:
            z = r["w"]
            assert z["three"] == (split == "test") or split == "natural"
            assert w.solve(z)[1] == independent(z["table"], list(range(8)), 0, 2)
            assert len(set(z["names"])) == 8
            if split != "natural":
                assert w.type_of(z) == r["stratum"]
            assert w.prompt(z, []) == w.prompt(
                {k: z[k] for k in ("table", "names")}, []
            )
    for e in rows:
        z = RAW["train"][e["i"]]["w"]
        alive, b = w.posterior(z, e["history"])
        assert w.winner(independent(z["table"], alive, e["turn"], b)) == e["plan"]
        assert e["text"] == w.prompt(
            {k: z[k] for k in ("table", "names")}, e["history"]
        )
        ids, opts = encode(e["text"])
        for a in (0, 1):
            item = datum(e["text"], a)
            assert item.model_input.to_ints() == ids
            assert item.loss_fn_inputs["target_tokens"].tolist() == ids[1:] + [opts[a]]
    for bad in (True, "A", 2, -1, None):
        try:
            w.step(z, [], bad, 1)
        except ValueError:
            pass
        else:
            raise AssertionError("illegal action")
    for bad in ([(0, 10)], [(0, 2)] * 4):
        try:
            if len(bad) == 4:
                w.step(z, bad, 1, 1)
            else:
                w.posterior(z, bad)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid observation or exhausted budget")
    batches = training()
    active = sum(batches, [])
    assert len({(e["i"], e["turn"]) for e in active}) == len(active)
    assert len(set(e["i"] for e in active)) == 256
    assert sum(e["turn"] == 0 and e["plan"] != e["greedy"] for e in active) == 128
    stats = dict(
        examples=len(rows),
        active=len(active),
        differ=sum(e["plan"] != e["greedy"] for e in active),
        tokens=sum(len(encode(e["text"])[0]) for e in active),
        by_turn=Counter(e["turn"] + 1 for e in active),
        choices={a: Counter(e[a] for e in active) for a in ["plan", "greedy"]},
        batch_sizes=[len(b) for b in batches],
        max_batch_tokens=max(
            sum(len(encode(e["text"])[0]) for e in b) for b in batches
        ),
        dataset=w.sha(rows),
        files={
            p: filehash(p)
            for p in ["worlds.py", "worlds.json", "dataset.py", "teacher.json"]
        },
    )
    print(json.dumps(stats, indent=2))
    return stats


if __name__ == "__main__":
    s = check()
    (D / "audit.json").write_text(json.dumps(s, indent=2) + "\n")
    (D / "examples.jsonl").write_text("".join(w.dump(e) + "\n" for e in examples()))
