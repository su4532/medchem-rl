"""Public-input-only, frozen base Inkling sampling subprocess. No environment data."""
import asyncio
import contextlib
import dataclasses
import importlib.metadata
import json
import sys
import traceback

FREE_MODEL = 'thinkingmachines/Inkling-2-Mini:peft:65536:free'


def json_value(value):
    """Tinker sampling returns dataclasses; REST objects can instead be Pydantic."""
    import numpy as np
    if dataclasses.is_dataclass(value):
        return {field.name:json_value(getattr(value,field.name)) for field in dataclasses.fields(value)}
    if hasattr(value,'model_dump'):
        return value.model_dump(mode='json')
    if isinstance(value,np.ndarray):
        return value.tolist()
    if isinstance(value,np.generic):
        return value.item()
    if isinstance(value,dict):
        return {k:json_value(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):
        return [json_value(v) for v in value]
    return value


def sample_json(response):
    raw=json_value(response)
    for seq,original in zip(raw['sequences'],response.sequences,strict=True):
        seq.update(tokens=json_value(original.tokens),logprobs=json_value(original.logprobs))
    return raw


def response_limit(input_tokens, config):
    remaining = config['max_sequence_tokens'] - input_tokens
    if remaining <= 0:
        raise RuntimeError('Input fills the model context; no observation truncation allowed')
    return min(config['max_new_tokens'], remaining)


def encode(messages, config):
    from tml_renderers import chat, renderers
    from tml_renderers.tinker import token_spans_to_tinker_model_input
    renderer = renderers.Inkling2(effort=config['effort'])
    native = chat.MessageList.from_openai_chat_dicts(messages)
    if native.to_openai_chat_dicts() != messages:
        raise RuntimeError('Public message roundtrip changed')
    spans, parser = renderer.render_for_completion(native)
    prompt = token_spans_to_tinker_model_input(spans)
    decoded = renderer.tokenizer.decode(prompt.to_ints())
    if not all(m['content'] in decoded for m in messages):
        raise RuntimeError('Renderer dropped public instructions')
    response_limit(len(prompt.to_ints()), config)
    return renderer, prompt, parser


def decode(renderer, parser, raw):
    from tml_renderers import chat
    seq = raw['sequences'][0]
    parsed = chat.MessageList.from_messages(parser.parse_tokens(seq['tokens']).messages).to_openai_chat_dicts()
    texts = [m['content'] for m in parsed if m.get('role')=='assistant' and isinstance(m.get('content'),str) and m['content'].strip()]
    if len(texts) != 1 or any(m.get('tool_calls') for m in parsed):
        raise ValueError('Expected one assistant final answer without tools')
    return texts[0], parsed


async def serve():
    """One public-only SDK process multiplexes independent seeded requests."""
    import tinker
    service = sampler = None
    output = sys.stdout
    tasks = set()
    init_lock = asyncio.Lock()

    async def initialize(config):
        nonlocal service, sampler
        if config['model'] != FREE_MODEL:
            raise ValueError('Only the free model route is authorized')
        versions = {n: importlib.metadata.version(n) for n in ('tinker', 'tml-renderers', 'torch', 'numpy')}
        if versions != config['worker_versions']:
            raise RuntimeError('Sampling dependency drift')
        async with init_lock:
            if service is None:
                caps = (await tinker.RestClient().get_server_capabilities()).model_dump(mode='json')
                found = next((m for m in caps['supported_models'] if m['model_name'] == FREE_MODEL), None)
                if not found or not found['sampleable'] or found['max_context_length'] != config['max_sequence_tokens']:
                    raise RuntimeError('Required free route/context is unavailable')
                with contextlib.redirect_stdout(sys.stderr):
                    service = tinker.ServiceClient(display_name='Inkling full frontier: 20 targets, five budgets, cache-aware')
                    sampler = await service.create_sampling_client_async(base_model=FREE_MODEL)
                info = dict(capabilities=caps, model=found, versions=versions,
                    session_id=service.holder.get_session_id(),
                    sampler_handle=json_value(sampler.get_sampler_handle()),
                    sdk_concurrency_config={k: v for k, v in json_value(service.holder.get_client_config()).items()
                        if 'sample' in k and ('concurrent' in k or 'future' in k)})
                return info
        return dict(model=FREE_MODEL, versions=versions)

    async def one(request):
        rid = request['id']
        try:
            config = request['config']
            if request.get('initialize_only'):
                result = await initialize(config)
            else:
                versions = {n: importlib.metadata.version(n) for n in ('tinker', 'tml-renderers', 'torch', 'numpy')}
                if config['model'] != FREE_MODEL or versions != config['worker_versions']:
                    raise RuntimeError('Model or dependency drift')
                with contextlib.redirect_stdout(sys.stderr):
                    renderer, prompt, parser = encode(request['messages'], config)
                    limit = response_limit(len(prompt.to_ints()), config)
                if request.get('audit_only'):
                    result = dict(input_ids=prompt.to_ints(), decoded=renderer.tokenizer.decode(prompt.to_ints()),
                        effective_max_new_tokens=limit, versions=versions)
                else:
                    await initialize(config)
                    params = tinker.SamplingParams(max_tokens=limit, temperature=config['temperature'],
                        top_p=config['top_p'], top_k=config['top_k'], stop=renderer.stop(), seed=request['seed'])
                    response = await asyncio.wait_for(sampler.sample(prompt=prompt, num_samples=1, sampling_params=params),
                        timeout=config['sample_timeout_seconds'])
                    raw = sample_json(response)
                    seq = raw['sequences'][0]
                    result = dict(raw=raw, input_ids=prompt.to_ints(), sampling_params=json_value(params),
                        output_tokens=len(seq['tokens']), input_tokens=len(prompt.to_ints()),
                        prompt_cache_hit_tokens=raw.get('prompt_cache_hit_tokens',0), ended_with_eos=seq['stop_reason'] == 'stop',
                        effective_max_new_tokens=limit, text='')
                    if result['ended_with_eos']:
                        try:
                            result['text'], result['parsed_messages'] = decode(renderer, parser, raw)
                        except (ValueError, TypeError) as exc:
                            result['parse_error'] = str(exc)
            value = dict(id=rid, ok=True, result=result)
        except Exception as exc:
            value = dict(id=rid, ok=False, error_type=type(exc).__name__, error=str(exc))
        output.write(json.dumps(value, ensure_ascii=False) + '\n')
        output.flush()

    try:
        while line := await asyncio.to_thread(sys.stdin.readline):
            task = asyncio.create_task(one(json.loads(line)))
            tasks.add(task)
            task.add_done_callback(tasks.discard)
        if tasks:
            await asyncio.gather(*tasks)
    finally:
        if service:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(service.close('success'), 30)


if __name__ == '__main__':
    asyncio.run(serve())


