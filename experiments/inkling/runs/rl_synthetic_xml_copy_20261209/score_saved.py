"""Score canonical XML on the saved update without publishing any weights."""
import asyncio
import fcntl
import math
from pathlib import Path
from statistics import mean
import time

from mixed_run import coin, runner


OUT = runner.OUT / "forward-evaluation"


async def run():
    OUT.mkdir(exist_ok=True)
    with (runner.OUT / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (OUT / "report.json").exists():
            return
        plan = coin.read(runner.OUT / "plan.json")
        saved = coin.read(runner.OUT / "resume.json")
        initial = coin.read(coin.REFERENCE / "private/shared-initial.json")
        if set(plan["held_out"]) & set(plan["training"]):
            raise RuntimeError("Evaluation targets overlap training")
        meter = coin.Meter(OUT / "usage.json", 1)
        names = (("baseline", initial["state"]), (f"step-{saved['step']:02d}", saved["weights"]))
        outcomes = {}
        for name, path in names:
            report = OUT / f"{name}.json"
            if report.exists():
                outcomes[name] = coin.read(report)
                continue
            runner.status("forward-only-restore", checkpoint=name)
            await coin.require_training_slot()
            backend = coin.NativeBackend(runner.CONFIG, meter)
            backend.service = runner.tinker.ServiceClient(display_name=f"XML forward scoring {name}")
            ok = False
            try:
                client = await meter.wait(backend.service.create_training_client_from_state(path))
                info = client.get_info().model_dump(mode="json")
                if info["model_data"]["model_name"] != coin.FREE_MODEL or info["lora_rank"] != runner.CONFIG["rank"]:
                    raise RuntimeError("Unexpected scoring model")
                tagged = [(n, runner.input_ids(plan["mode"], n)) for n in plan["held_out"]]
                data, widths = [], []
                for n, prefix in tagged:
                    for text in (f"<answer>{n}</answer>", str(n)):
                        completion = runner.RENDERER.tokenizer.encode_ordinary(text)
                        completion.extend((runner.MESSAGE_END, runner.SAMPLING_END))
                        ids = prefix + completion
                        data.append(runner.tinker.Datum(
                            model_input=runner.tinker.ModelInput.from_ints(ids[:-1]),
                            loss_fn_inputs={"target_tokens": ids[1:],
                                            "weights": [0.] * (len(prefix) - 1) + [1.] * len(completion)},
                        ))
                        widths.append(len(completion))
                runner.status("forward-only-scoring", checkpoint=name, rows=len(data))
                probs = []
                for start in range(0, len(data), 24):
                    result = await meter.wait(client.forward(data[start:start+24], "cross_entropy"))
                    for item, width in zip(result.loss_fn_outputs, widths[start:start+24], strict=True):
                        values = item["logprobs"].to_torch().flatten()[-width:]
                        log_prob = math.fsum(values.tolist())
                        if len(values) != width or not math.isfinite(log_prob):
                            raise RuntimeError("Invalid teacher-forced score")
                        probs.append(math.exp(log_prob))
                pairs = [dict(number=number, xml=p_xml, plain=p_plain,
                              xml_share=p_xml / (p_xml + p_plain))
                         for (number, _), p_xml, p_plain in zip(tagged, probs[::2], probs[1::2], strict=True)]
                outcomes[name] = dict(policy=path, rows=pairs,
                                      xml_probability=mean(row["xml"] for row in pairs),
                                      plain_probability=mean(row["plain"] for row in pairs),
                                      xml_share=mean(row["xml_share"] for row in pairs))
                coin.save(report, outcomes[name])
                ok = True
            finally:
                await coin.close_completed(backend, ok, OUT)
        coin.save(OUT / "report.json", dict(initial=outcomes[names[0][0]], after=outcomes[names[1][0]],
                                          scored_update=saved["step"], source=coin.digest(Path(__file__))))
        runner.status("forward-evaluation-complete", completed=saved["step"])


if __name__ == "__main__":
    try:
        asyncio.run(run())
    except BaseException as exc:
        coin.save(OUT / "interruption.json", dict(error=type(exc).__name__, reason=str(exc), at=time.time()))
        raise
