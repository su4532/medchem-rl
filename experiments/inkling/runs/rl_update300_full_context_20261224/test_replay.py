import asyncio
import json
from pathlib import Path
import tempfile
import evaluate as ev


async def check():
    b, cases, panel, selection, state, base = ev.prepare()
    target = selection["heldout_targets"][0]
    ref = ev.OLD / "evaluation/update-300" / target
    previous = ev.read(ref / "summary.json")["episodes"]
    seeds = [res["seed"] for res in previous]
    seen = {}
    for i, res in enumerate(previous):
        for j in range(res["turns"]):
            key = ev.provider.seed_for(res["seed"], j) % (2**31 - 1)
            assert key not in seen
            seen[key] = ref / f"sample-{i:02d}" / f"raw-{j:03d}.json.gz"

    class Fixture:
        async def sample(self, *, prompt, num_samples, sampling_params):
            await asyncio.sleep(0)
            assert num_samples == 1
            assert sampling_params.max_tokens + len(prompt.to_ints()) == 65536
            assert sampling_params.max_tokens > 16384
            return ev.provider.read_trace(seen.pop(sampling_params.seed))

    with tempfile.TemporaryDirectory(dir=ev.ROOT) as scratch:
        # Historical output serves only as a fixture. No new model calls or result reuse.
        folder = Path(scratch)
        sample_json = ev.provider.sample_json
        ev.provider.sample_json = lambda raw: raw
        try:
            for _ in range(2):
                results, traces = await b.batch(Fixture(), folder, seeds, state, *cases[target])
                assert results == previous and not seen
                for i, lane in enumerate(traces):
                    for j, record in enumerate(lane):
                        old = ev.provider.read_trace(ref / f"sample-{i:02d}" / f"turn-{j:03d}.json.gz")
                        new_cap = 65536 - len(record["input_ids"])
                        assert record["sampling_params"] == dict(old["sampling_params"], max_tokens=new_cap)
                        assert record["observation"] == dict(old["observation"], response_token_limit=new_cap)
                        assert record["messages"][0] == old["messages"][0]
            print("Concurrent replay and zero-request restart passed", sum(map(len, traces)), "turns")
        finally:
            ev.provider.sample_json = sample_json


if __name__ == "__main__":
    asyncio.run(check())
