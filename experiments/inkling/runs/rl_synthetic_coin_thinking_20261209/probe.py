"""Verify that the native completion path actually generates thinking."""
import asyncio
import importlib.util
from pathlib import Path

from tml_renderers import chat, renderers
from tml_renderers.tinker import token_spans_to_tinker_model_input

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('coin_original', ROOT.parent / 'rl_synthetic_coin_positive_control_balanced_20261208/run.py')
coin = importlib.util.module_from_spec(spec)
spec.loader.exec_module(coin)

async def run():
    out = ROOT / 'probe'
    original = coin.read(coin.OUT / 'starting-batch.json')
    renderer = renderers.Inkling2(effort=.05)
    spans, parser = renderer.render_for_completion(chat.MessageList.from_openai_chat_dicts(original['candidate']['messages']))
    model_input = token_spans_to_tinker_model_input(spans)
    coin.save(out / 'prompt.json', dict(messages=original['candidate']['messages'], input_ids=model_input.to_ints(), decoded=renderer.tokenizer.decode(model_input.to_ints()), stop=renderer.stop(), effort=.05))
    initial = coin.read(coin.REFERENCE / 'private/shared-initial.json')
    service = coin.tinker.ServiceClient(display_name='Coin thinking verification')
    ok = False
    try:
        sampler = await service.create_sampling_client(model_path=initial['sampler'])
        async def one(i):
            path = out / f'sample-{i}.json'
            if path.exists():
                return coin.read(path)
            params = coin.tinker.SamplingParams(max_tokens=2048, temperature=1., top_p=1., top_k=-1, stop=renderer.stop(), seed=912090000+i)
            response = await sampler.sample(prompt=model_input, num_samples=1, sampling_params=params)
            raw = coin.sample_json(response)
            tokens = raw['sequences'][0]['tokens']
            parsed = parser.parse_tokens(tokens)
            messages = chat.MessageList.from_messages(parsed.messages).to_openai_chat_dicts()
            result = dict(seed=912090000+i, behavior_version=initial['state'], input_ids=model_input.to_ints(), raw=raw, decoded=renderer.tokenizer.decode(tokens), messages=messages, sampling_params=params.model_dump(mode='json'))
            coin.save(path, result)
            return result
        rows = await asyncio.gather(*(one(i) for i in range(8)))
        for row in rows:
            print(dict(seed=row['seed'], tokens=len(row['raw']['sequences'][0]['tokens']), stop=row['raw']['sequences'][0]['stop_reason'], messages=row['messages']), flush=True)
        ok = True
    finally:
        await service.close('success' if ok else 'errored')

if __name__ == '__main__':
    asyncio.run(run())
