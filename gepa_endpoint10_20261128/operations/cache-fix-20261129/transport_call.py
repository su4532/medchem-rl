async def call(directory, obs, strategy, sampling_seed, *, mock_endpoint=None):
    require_isolation()
    deadline_path=ROOT/'operations/cache-fix-20261129/deadline.json'
    allowance=min(1850,json.loads(deadline_path.read_text())['deadline']-time.time()) if deadline_path.exists() else 1850
    if allowance<=0:raise TimeoutError('Endpoint experiment reached its fixed wall deadline')
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    request = dict(model=MODEL, observation=obs, strategy=strategy, sampling_seed=sampling_seed,
                   max_tokens=MAX_TOKENS, temperature=.6, mock=mock_endpoint is not None)
    request_path = directory/'request.json'
    if request_path.exists() and json.loads(request_path.read_text()) != request:
        raise RuntimeError('Saved request changed')
    if (directory/'response.json').exists():
        result = json.loads((directory/'response.json').read_text())
        for name, sha in result['evidence_hashes'].items():
            if hashlib.sha256((directory/name).read_bytes()).hexdigest() != sha:
                raise RuntimeError('Saved model evidence changed')
        return result
    if (directory/'started.json').exists():
        raise RuntimeError('Unresolved SDK call; no automatic resubmission')
    save(request_path, request)
    save(directory/'started.json', dict(unix=time.time()))
    runtime = ROOT/'qwen-runtime'
    key = 'offline-test-credential' if mock_endpoint else bridge_library.load_key()
    bridge = bridge_library.Bridge(directory/'bridge', key,
        endpoint=mock_endpoint or bridge_library.ENDPOINT)
    started = time.monotonic()
    with bridge:
        prefix = 'model_providers.gepa_qwen.'
        overrides = {'model_provider':'gepa_qwen', 'forced_login_method':'chatgpt',
            prefix+'name':'GEPA Qwen bridge', prefix+'wire_api':'responses',
            prefix+'base_url':f'http://127.0.0.1:{bridge.server.server_port}/v1',
            prefix+'http_headers.X-Pocket-Bridge-Token':bridge.token,
            prefix+'requires_openai_auth':False, prefix+'supports_websockets':False,
            prefix+'request_max_retries':0, prefix+'stream_max_retries':0,
            prefix+'stream_idle_timeout_ms':1850000}
        events=[]
        async with AsyncCodex(configuration(runtime, directory, overrides, effort='high')) as client:
            thread = await client.thread_start(model=MODEL, approval_mode=ApprovalMode.deny_all,
                sandbox=Sandbox.read_only, cwd=str(runtime/'empty'), ephemeral=False,
                base_instructions=strategy, developer_instructions='', service_tier='priority')
            save(directory/'thread.json', dict(thread_id=thread.id))
            turn = await thread.turn(canonical(dict(observation=obs,sampling_seed=sampling_seed)),
                                     effort='high', summary='none')
            save(directory/'turn.json', dict(thread_id=thread.id,turn_id=turn.id))
            async with asyncio.timeout(allowance):
                with (directory/'events.jsonl').open('x') as f:
                    async for event in turn.stream():
                        record=dict(method=event.method, params=event.payload.model_dump(mode='json',by_alias=True))
                        f.write(json.dumps(record)+'\n');f.flush();events.append(record)
                        if event.method in ('model/rerouted','thread/compacted'):
                            raise RuntimeError('Model routing or context changed')
        normalize_events(events)
    folders=list((directory/'bridge').glob('request-*'))
    assert len(folders)==1
    raw=json.loads((folders[0]/'upstream-response.json').read_text())
    wire=json.loads((folders[0]/'upstream-wire.json').read_text())
    assert wire['messages']==[dict(role='system',content=strategy),dict(role='user',content=canonical(obs))]
    assert wire['seed']==sampling_seed and raw['finish_reason']=='stop'
    save(directory/'template-audit.json',verify_template(wire,None if mock_endpoint else raw['usage']))
    names=['request.json','events.jsonl','bridge/request-0000/upstream-wire.json',
           'bridge/request-0000/upstream.sse','bridge/request-0000/upstream-response.json',
           'bridge/request-0000/receipt.json']
    result=dict(text=raw['content'], reasoning=raw['reasoning_content'], usage=raw['usage'],
        elapsed_seconds=time.monotonic()-started,
        provider_seconds=json.loads((folders[0]/'receipt.json').read_text())['elapsed_seconds'],
        evidence_hashes={n:hashlib.sha256((directory/n).read_bytes()).hexdigest() for n in names})
    save(directory/'response.json',result)
    return result
