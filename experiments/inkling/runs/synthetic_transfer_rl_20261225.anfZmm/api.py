from pathlib import Path
import tinker, json, os, hashlib, gzip, math, time
from datetime import datetime, timezone
import numpy as np
from access import FREE, check
from tml_renderers import chat, renderers
from tml_renderers.tinker import (
    token_spans_to_tinker_model_input,
    training_example_to_tinker_model_input_and_weights,
)

D = Path(__file__).resolve().parent
R = renderers.Inkling2(effort=0.0)


def utc():
    return datetime.now(timezone.utc).isoformat()


def dump(x):
    return json.dumps(x, separators=(",", ":"), sort_keys=True, allow_nan=False)


def write(path, x):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    with gzip.open(tmp, "wt") if path.suffix == ".gz" else open(tmp, "w") as f:
        f.write(dump(x) + "\n")
    os.replace(tmp, path)


def read(p):
    with gzip.open(p, "rt") if str(p).endswith(".gz") else open(p) as f:
        return json.load(f)


def log(event, **kw):
    row = dict(time=utc(), event=event, **kw)
    print(dump(row), flush=True)
    with open(D / "events.jsonl", "a") as f:
        f.write(dump(row) + "\n")


def inp(text):
    spans, _ = R.render_for_completion(
        chat.MessageList.from_openai_chat_dicts([dict(role="user", content=text)])
    )
    ids = token_spans_to_tinker_model_input(spans).to_ints()
    assert text in R.tokenizer.decode(ids)
    return ids


def audit(text):
    ids = inp(text)
    pref = None
    options = []
    for a in [str(i) for i in range(1, 201)]:
        (ex,) = R.render_for_sft(
            chat.MessageList.from_openai_chat_dicts(
                [dict(role="user", content=text), dict(role="assistant", content=a)]
            )
        )
        x, w = training_example_to_tinker_model_input_and_weights(ex)
        toks = x.to_ints()
        assert toks[: len(ids)] == ids and not any(w[: len(ids)])
        pre = toks[len(ids) : len(ids) + 2]
        assert R.tokenizer.decode(pre) == "<|message_model|><|content_text|>" and (
            pref is None or pre == pref
        )
        pref = pre
        opts = toks[len(ids) + 2 : -2]
        assert len(opts) == 1 and R.tokenizer.decode(opts) == a, (a, opts)
        options.append(opts[0])
    assert len(set(options)) == len(options)
    return pref, options


def datum(ids, opts, weights=None):
    n = len(ids)
    K = len(opts)
    assert n < 65536 and K > 0

    def tensor(values, dtype):
        return tinker.TensorData(
            data=list(values),
            dtype=dtype,
            shape=[n, K],
            sparse_crow_indices=[0] * n + [K],
            sparse_col_indices=list(range(K)),
        )

    target = tensor(opts, "int64")
    weights0 = tensor([1 / K] * K if weights is None else weights, "float32")
    return tinker.Datum(
        model_input=tinker.ModelInput.from_ints(ids),
        loss_fn_inputs={"target_tokens": target, "weights": weights0},
    )


def receipt(z):
    return dict(
        metrics=z.metrics,
        output_type=z.loss_fn_output_type,
        outputs=[
            {
                k: dict(
                    data=v.data,
                    rows=v.sparse_crow_indices,
                    cols=v.sparse_col_indices,
                    shape=v.shape,
                    dtype=str(v.dtype),
                )
                for k, v in o.items()
            }
            for o in z.loss_fn_outputs
        ],
    )


if __name__ == "__main__":
    info = check()
    txt = "Pick one ID to test. Reply with the number only.\n1 low\n2 high\n3 low"
    pref, tokens = audit(txt)
    write("tokens.json", dict(prefix=pref, options=tokens))
    log("encoding_ok", prefix=pref, count=len(tokens))
    service = tinker.ServiceClient(
        display_name="Synthetic transfer | action encoding check",
        user_metadata={"experiment": D.name},
    )
    try:
        tr = service.create_lora_training_client(
            base_model=FREE,
            rank=8,
            seed=94721,
            train_mlp=True,
            train_attn=True,
            train_unembed=False,
        ).result(timeout=240)
        log("access_probe", model=tr.model_id)
        write(
            "access_check.json",
            dict(
                model=tr.get_info().model_dump(mode="json"),
                model_id=tr.model_id,
                text=txt,
                info=info,
            ),
        )
        ids = inp(txt) + pref
        test = [3, 5, 16, 64, 185]
        t = time.monotonic()
        res = tr.forward(
            [datum(ids, tokens[:k]) for k in test], loss_fn="cross_entropy"
        ).result(timeout=180)
        write("access_forward.json.gz", receipt(res))
        log(
            "test_forward",
            duration=time.monotonic() - t,
            table=[
                (
                    o["logprobs"].shape,
                    np.asarray(o["logprobs"].tolist())
                    .reshape(len(ids), -1)[-1, :3]
                    .tolist(),
                )
                for o in res.loss_fn_outputs
            ],
        )
    finally:
        service.close("success" if "res" in globals() else "errored").result(timeout=90)
