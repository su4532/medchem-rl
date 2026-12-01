"""Versioned continuation: private SDK config and bounded recorded recovery.

Provider-incomplete attempts are retained, never parsed as actions, and replaced
at most twice with identical inputs/seeds. A replacement is a new generation,
not a claim to have resumed an interrupted provider generation.
"""
import asyncio
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import traceback

OP=Path(__file__).resolve().parent
ROOT=OP.parents[1]
spec=importlib.util.spec_from_file_location('cache_fix',ROOT/'operations/cache-fix-20261129/continue.py')
fix=importlib.util.module_from_spec(spec);spec.loader.exec_module(fix)
ex=fix.ex;tr=fix.tr;old=fix.recovery
import memory_history_sdk as sdk
from hybrid_effort_codex import require_isolation

read=old.read
sha=old.sha
LOCK=threading.RLock()
LIVE={'controller_pid':os.getpid(),'controller_running':True,'stage':'starting','active_decisions':{},'last_failure':None}
BACKOFF=(15,60)
MAX_ATTEMPTS=3
BASE_CALL=None
ORIGINAL_ASTRA=ex.reviewer.Astra


def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.tmp');temp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');temp.replace(path)


def event(kind,**data):
    with LOCK:
        value={'event':kind,'unix':time.time(),**data}
        with (OP/'events.jsonl').open('a') as f:f.write(json.dumps(value)+'\n')
        if kind in ('attempt_failed','attempts_exhausted'):LIVE['last_failure']=value
        LIVE['last_event']=value
        heartbeat()


def heartbeat():
    with LOCK:
        value={**LIVE,'checked_unix':time.time(),'corrected_continuation':str(OP)}
        save(OP/'run-status.json',value)
        if not LIVE.get('offline_audit'):save(ROOT/'run-status.json',value)


def set_status(stage,**data):
    with LOCK:LIVE.update(stage=stage,**data);heartbeat()


def stable_configuration(runtime,directory=None,overrides=None,*,effort='high'):
    home=require_isolation();marker=read(home/'benchmark-config.json')
    assert not (home/'config.toml').is_symlink()
    assert sha(home/'config.toml')==marker['sha256']
    settings=dict(overrides or {});settings.update(model_reasoning_effort=effort,mcp_servers={})
    return sdk.configuration(runtime,settings)


def preflight():
    expected=read(ROOT/'audit/audit.json')['sdk_executable_sha256']
    assert sha(sdk.executable())==expected,'SDK executable changed; re-audit required'
    for runtime,effort in [(ROOT/'qwen-runtime','high'),(ROOT/'runtime','low')]:
        cfg=stable_configuration(runtime,effort=effort)
        args=list(cfg.launch_args_override)
        args=args[:args.index('app-server')]+['app-server','--print-startup-config']
        result=subprocess.run(args,cwd=cfg.cwd,env={**os.environ,**cfg.env},capture_output=True,text=True,timeout=30)
        assert result.returncode==0 and not json.loads(result.stdout).get('error'),'SDK configuration preflight failed'
    save(OP/'preflight.json',{'status':'PASS','unix':time.time(),'model_calls':0,
        'private_home':str(require_isolation()),'sdk_sha256':expected,
        'runtime_sha256':{str(p.relative_to(ROOT)):sha(p) for runtime in ['qwen-runtime','runtime']
            for p in (ROOT/runtime).glob('*') if p.is_file()}})


def expected_request(obs,strategy,seed,mock):
    return {'model':tr.MODEL,'observation':obs,'strategy':strategy,'sampling_seed':seed,
            'max_tokens':tr.MAX_TOKENS,'temperature':.6,'mock':mock}


def finished(folder,expected):
    """Only complete, integrity-checked provider evidence may finish a decision."""
    folder=Path(folder)
    if (folder/'request.json').exists():assert read(folder/'request.json')==expected,'Saved request changed'
    if (folder/'response.json').exists():
        record=read(folder/'response.json')
        assert all(sha(folder/name)==value for name,value in record['evidence_hashes'].items()),'Saved evidence changed'
        return dict(record,finish_reason='stop')
    bridge=folder/'bridge/request-0000'
    if not (bridge/'upstream-response.json').exists():return None
    raw=read(bridge/'upstream-response.json');wire=read(bridge/'upstream-wire.json')
    stream=(bridge/'upstream.sse').read_text()
    assert 'data: [DONE]' in stream and tr.bridge_library.assemble_sse(stream)==raw
    assert wire['messages']==[{'role':'system','content':expected['strategy']},
        {'role':'user','content':ex.canonical(expected['observation'])}]
    assert wire['model']==raw['model']==tr.MODEL
    assert wire['seed']==expected['sampling_seed'] and wire['temperature']==.6 and wire['max_tokens']==8192
    assert raw['finish_reason'] in ('stop','length'),'Unsupported provider termination'
    if raw['finish_reason']=='length':assert raw['usage']['completion_tokens']==8192
    tr.verify_template(wire,None if expected['mock'] else raw['usage'])
    paths=[folder/'request.json',bridge/'upstream-wire.json',bridge/'upstream-response.json',bridge/'upstream.sse']
    return {'text':raw['content'],'reasoning':raw['reasoning_content'],'usage':raw['usage'],
        'finish_reason':raw['finish_reason'],'evidence_hashes':{str(p.relative_to(folder)):sha(p) for p in paths},
        'recovered_from_complete_provider_evidence':True}


def classification(folder,error=None):
    if isinstance(error,(AssertionError,KeyboardInterrupt,SystemExit)):raise error
    message=str(error or '')
    if any(x in message for x in ['Saved request changed','Saved model evidence changed','Model routing or context changed']):
        raise RuntimeError('Non-retryable evidence or model-contract error')
    bridge=Path(folder)/'bridge'
    if list(bridge.glob('rejected-*.json')):raise RuntimeError('Non-retryable bridge contract rejection')
    for p in bridge.glob('request-*/upstream.sse'):
        if 'data: [DONE]' in p.read_text() and not (p.parent/'upstream-response.json').exists():
            raise RuntimeError('Non-retryable completed provider stream contract error')
    for p in bridge.glob('request-*/error.json'):
        status=read(p).get('http_status')
        if status in (400,401,403,404,405,422):raise RuntimeError(f'Non-retryable provider HTTP status {status}')
    sent=bool(list(bridge.glob('request-*/started.json')))
    return 'replacement_after_uncertain_dispatch' if sent else 'retry_before_provider_dispatch'


def attempt_paths(logical,kind='qwen'):
    key=hashlib.sha256(str(Path(logical).resolve()).encode()).hexdigest()
    return key,OP/f'{kind}-attempts'/key


def deadline_ok():
    if (OP/'STOP').exists():raise RuntimeError('Operator stop requested')
    if time.time()>=read(OP/'deadline.json')['deadline']:raise TimeoutError('Restart wall deadline reached')


async def call(logical,obs,strategy,seed,*,mock_endpoint=None,cache_only=False):
    logical=Path(logical);expected=expected_request(obs,strategy,seed,mock_endpoint is not None)
    key,attempt_root=attempt_paths(logical)
    for index in range(MAX_ATTEMPTS):
        kind=None
        folder=logical if index==0 else attempt_root/f'attempt-{index:03d}'
        record=finished(folder,expected)
        if record is not None:
            if index:
                save(OP/'resolved'/f'{key}.json',{'logical_turn':str(logical),'selected_attempt':str(folder),
                    'attempt_index':index,'request_sha256':hashlib.sha256(ex.canonical(expected).encode()).hexdigest(),
                    'finish_reason':record['finish_reason'],'new_generation_not_stream_resume':True})
            return record
        existed=(folder/'started.json').exists()
        if existed:
            kind=classification(folder)
        else:
            if cache_only:raise RuntimeError('Unfinished decision in cache-only replay')
            deadline_ok()
            if index:
                event('replacement_starting',logical_turn=str(logical),attempt=index,
                    previous_classification=classification(logical if index==1 else attempt_root/f'attempt-{index-1:03d}'))
                await asyncio.sleep(BACKOFF[index-1]);deadline_ok()
            with LOCK:LIVE['active_decisions'][key]={'logical_turn':str(logical),'attempt':index,'started_unix':time.time()}
            event('attempt_started',logical_turn=str(logical),attempt=index)
            try:
                await BASE_CALL(folder,obs,strategy,seed,mock_endpoint=mock_endpoint)
            except Exception as error:
                record=finished(folder,expected)
                if record is None:
                    kind=classification(folder,error)
                    event('attempt_failed',logical_turn=str(logical),attempt=index,classification=kind,error_type=type(error).__name__)
            finally:
                with LOCK:LIVE['active_decisions'].pop(key,None)
            record=finished(folder,expected)
            if record is not None:
                # Re-enter through the same deterministic selection path.
                return await call(logical,obs,strategy,seed,mock_endpoint=mock_endpoint,cache_only=True)
            if kind is None:
                raise RuntimeError('Transport returned without a complete provider record')
        receipt=OP/'failures'/f'{key}-{index:03d}.json'
        if not receipt.exists():
            save(receipt,{'logical_turn':str(logical),'attempt_path':str(folder),'classification':kind,
                'attempt_index':index,'assay_executed':False,'unix':time.time(),
                'evidence_sha256':{str(p.relative_to(folder)):sha(p) for p in folder.rglob('*') if p.is_file()}})
    event('attempts_exhausted',logical_turn=str(logical),attempts=MAX_ATTEMPTS)
    raise RuntimeError('Recovery attempt allowance exhausted; saved outcomes remain unscored')


async def episode(self,item,strategy,*,scope='episodes',mock_endpoint=None,cache_only=False):
    directory,strategy=old.identity(item,strategy,scope)
    percent=item['assay_budget_percent']
    ep=ex.Episode(ex.budget_row(self.rows[item['environment_id']],percent),self.data[item['environment_id']])
    trace=[];feedback=[];rejected=0
    while not ep.terminal:
        obs=ex.observation(ep,feedback,percent);obs['response_token_limit']=tr.MAX_TOKENS
        record=await call(directory/f'turn-{len(trace):03d}',obs,strategy,
            ex.seed_for(item['seed'],len(trace))%2147483647,mock_endpoint=mock_endpoint,cache_only=cache_only)
        t={'observation':obs,'response':'<think>'+record['reasoning']+'</think>'+record['text'],'action':None,'error':None}
        if record['finish_reason']=='length':
            t.update(response='<think>'+record['reasoning']+record['text'],error='output_limit');ep.ending='output_limit'
        else:
            try:
                t['action']=ex.parse(record['text']);ep.step(t['action']);feedback=[];rejected=0
            except ex.InvalidAction as error:
                t['error']=str(error);rejected+=1;feedback.append({'error':str(error),'remaining_corrections':3-rejected})
                if rejected==3:ep.ending='protocol_failure'
        trace.append(t)
    value={'result':{'item':item,'adapter':'off','contract':'shaped',**ex.shaped_score(ep)},'trace':trace}
    path=directory/'episode.json'
    if path.exists():assert read(path)==value,'Completed episode changed'
    elif not cache_only:
        save(path,value);event('episode_complete',item=item,success=value['result']['success'],reward=value['result']['training_reward'])
    return value


class Astra(ORIGINAL_ASTRA):
    def __call__(self,prompt):
        text=prompt if isinstance(prompt,str) else json.dumps(prompt,ensure_ascii=False)
        key=hashlib.sha256(text.encode()).hexdigest();logical=self.directory/key
        if (logical/'response.json').exists():return read(logical/'response.json')['text']
        if len(list(self.directory.glob('*/response.json')))>=5:raise RuntimeError('Original five-proposal allowance reached')
        save(logical/'request.json',{'model':ex.reviewer.MODEL,'effort':'low','prompt':prompt,'input_text':text})
        return asyncio.run(self.recover(text,logical))

    async def recover(self,text,logical):
        key,attempt_root=attempt_paths(logical,'astra')
        for index in range(MAX_ATTEMPTS):
            folder=logical if index==0 else attempt_root/f'attempt-{index:03d}'
            response=folder/'response.json'
            if response.exists():
                value=read(response)
            else:
                events_path=folder/'events.jsonl'
                value=None
                if events_path.exists():
                    try:
                        events=[json.loads(line) for line in events_path.read_text().splitlines()]
                        parsed=sdk.normalize_events(events)
                    except (ValueError,RuntimeError):pass
                    else:
                        value={'text':parsed['response']['output'][0]['content'][0]['text'],'model':ex.reviewer.MODEL,
                            'effort':'low','thread_id':read(folder/'thread.json')['thread_id'],'usage':parsed['token_usage'],
                            'recovered_from_complete_sdk_evidence':True}
                        save(response,value)
                if value is None and not (folder/'attempt-started.json').exists() and not events_path.exists():
                    deadline_ok()
                    if index:await asyncio.sleep(BACKOFF[index-1]);deadline_ok()
                    save(folder/'attempt-started.json',{'unix':time.time(),'attempt':index,'prompt_sha256':hashlib.sha256(text.encode()).hexdigest()})
                    event('astra_attempt_started',attempt=index,prompt_sha256=key)
                    try:
                        async with asyncio.timeout(min(1850,read(OP/'deadline.json')['deadline']-time.time())):
                            await super().call(text,folder)
                    except Exception as error:
                        if isinstance(error,(AssertionError,ValueError)):raise
                        if 'model routing/context changed' in str(error):raise
                        event('attempt_failed',model='astra',attempt=index,prompt_sha256=key,error_type=type(error).__name__,
                            classification='replacement_after_uncertain_dispatch' if events_path.exists() else 'retry_before_provider_dispatch')
                    if response.exists():value=read(response)
                if value is None:continue
            if index:
                value=dict(value,recovery_source=str(folder),replacement_generation=True)
                save(logical/'response.json',value)
            return value['text']
        event('attempts_exhausted',model='astra',prompt_sha256=key,attempts=MAX_ATTEMPTS)
        raise RuntimeError('Astra recovery allowance exhausted')


def install():
    global BASE_CALL
    tr.configuration=stable_configuration;ex.reviewer.configuration=stable_configuration
    source=inspect.getsource(tr.call)
    original="deadline_path=ROOT/'started.json'"
    assert source.count(original)==1
    source=source.replace(original,"deadline_path=ROOT/'operations/restart-20261130/deadline.json'")
    path=OP/'transport_call.py';path.write_text(source)
    namespace=dict(tr.__dict__);exec(compile(source,str(path),'exec'),namespace)
    BASE_CALL=namespace['call'];ex.Endpoint.episode=episode


def run():
    install();preflight()
    source=inspect.getsource(fix.run)
    source=source.replace('install_transport();ex.reviewer.prepare_runtime();tr.prepare_runtime()','preflight()')
    source=source.replace("'deadline_unchanged':deadline","'restart_deadline':deadline")
    source=source.replace('deadline-time.time()-6*3600','deadline-time.time()-11*3600')
    path=OP/'continuation_run.py';path.write_text(source)
    namespace=dict(fix.__dict__);namespace.update(OP=OP,__file__=__file__,set_status=set_status,
        GuardedAstra=Astra,preflight=preflight,save=save)
    exec(compile(source,str(path),'exec'),namespace)
    namespace['run']()


if __name__=='__main__':
    stop=threading.Event()
    def pulse():
        while not stop.wait(30):heartbeat()
    threading.Thread(target=pulse,daemon=True).start()
    try:run()
    except BaseException as error:
        save(OP/'interruption.json',{'type':type(error).__name__,'message':str(error),'traceback':traceback.format_exc(),'unix':time.time()})
        set_status('interrupted',controller_running=False,error_type=type(error).__name__)
        raise
    else:set_status('complete',controller_running=False)
    finally:stop.set()
