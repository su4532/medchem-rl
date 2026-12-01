"""Operational recovery: honor completed length-limited generations as task endings.

Frozen prompts, reward, sampling, SDK evidence and GEPA sources are untouched.
No failed generation is resubmitted. Only active runtime remaining in the original
12-hour allowance is restored after the controller's stopped interval.
"""
import asyncio
import hashlib
import inspect
import json
from pathlib import Path
import sys
import time
import traceback

OP = Path(__file__).resolve().parent
ROOT = OP.parents[1]
sys.path.insert(0,str(ROOT))
import experiment as ex
import transport as tr


def read(path):return json.loads(Path(path).read_text())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def identity(item,strategy,scope='episodes'):
    percent=item['assay_budget_percent']
    if not strategy.endswith(ex.task_rules(percent)):
        assert strategy.endswith(ex.task_rules(5))
        strategy=strategy[:-len(ex.task_rules(5))]+ex.task_rules(percent)
    key=hashlib.sha256(ex.canonical(dict(item=item,strategy=strategy)).encode()).hexdigest()
    return ROOT/scope/key,strategy


def reconstruct(endpoint,item,strategy,scope='episodes'):
    directory,strategy=identity(item,strategy,scope)
    percent=item['assay_budget_percent']
    ep=ex.Episode(ex.budget_row(endpoint.rows[item['environment_id']],percent),endpoint.data[item['environment_id']])
    trace=[];feedback=[];rejected=0;length_evidence=None
    while not ep.terminal:
        turn=directory/f'turn-{len(trace):03d}'
        if not (turn/'request.json').exists():return None
        request=read(turn/'request.json')
        obs=ex.observation(ep,feedback,percent);obs['response_token_limit']=tr.MAX_TOKENS
        assert request==dict(model=tr.MODEL,observation=obs,strategy=strategy,
            sampling_seed=ex.seed_for(item['seed'],len(trace))%2147483647,max_tokens=tr.MAX_TOKENS,
            temperature=.6,mock=False)
        if (turn/'response.json').exists():
            record=read(turn/'response.json')
            assert all(sha(turn/name)==value for name,value in record['evidence_hashes'].items())
            t=dict(observation=obs,response='<think>'+record['reasoning']+'</think>'+record['text'],action=None,error=None)
            try:
                t['action']=ex.parse(record['text']);ep.step(t['action']);feedback=[];rejected=0
            except ex.InvalidAction as exc:
                t['error']=str(exc);rejected+=1
                feedback.append(dict(error=str(exc),remaining_corrections=3-rejected))
                if rejected==3:ep.ending='protocol_failure'
        else:
            bridge=turn/'bridge/request-0000'
            if not (bridge/'upstream-response.json').exists() or not (bridge/'upstream.sse').exists():return None
            raw=read(bridge/'upstream-response.json')
            if raw.get('finish_reason')!='length':return None
            assert tr.bridge_library.assemble_sse((bridge/'upstream.sse').read_text())==raw
            wire=read(bridge/'upstream-wire.json')
            assert wire['messages']==[dict(role='system',content=strategy),dict(role='user',content=ex.canonical(obs))]
            assert wire['max_tokens']==tr.MAX_TOKENS==8192 and wire['temperature']==.6
            assert wire['seed']==request['sampling_seed'] and wire['model']==raw['model']==tr.MODEL
            assert raw['usage']['completion_tokens']==8192
            template=tr.verify_template(wire,raw['usage'])
            assert 'output-limit failure' in obs['task']
            # Preserve any partial provider text as evidence; execute no action.
            t=dict(observation=obs,response='<think>'+raw['reasoning_content']+raw['content'],action=None,error='output_limit')
            ep.ending='output_limit'
            length_evidence=dict(turn=len(trace),directory=str(turn),finish_reason='length',
                max_output_tokens=8192,model_generation_resubmitted=False,assay_consumed=False,
                template=template,hashes={str(p.relative_to(ROOT)):sha(p) for p in
                    [turn/'request.json',turn/'events.jsonl',bridge/'upstream-wire.json',
                     bridge/'upstream-response.json',bridge/'upstream.sse',bridge/'error.json']})
        trace.append(t)
    value=dict(result=dict(item=item,adapter='off',contract='shaped',**ex.shaped_score(ep)),trace=trace)
    return directory,value,length_evidence


original_episode=ex.Endpoint.episode
async def recovered_episode(self,item,strategy,*,scope='episodes',mock_endpoint=None):
    if mock_endpoint is not None:
        return await original_episode(self,item,strategy,scope=scope,mock_endpoint=mock_endpoint)
    recovered=reconstruct(self,item,strategy,scope)
    if recovered is None:
        try:return await original_episode(self,item,strategy,scope=scope)
        except RuntimeError:
            recovered=reconstruct(self,item,strategy,scope)
            if recovered is None:raise
    directory,value,evidence=recovered
    if (directory/'episode.json').exists():assert read(directory/'episode.json')==value
    else:ex.save(directory/'episode.json',value)
    if evidence:
        ex.save(directory/'output-limit-recovery.json',dict(evidence=evidence,result=value['result']))
        print(json.dumps(dict(event='output_limit_accounted',item=item,measurements=value['result']['measurements'],
            reward=value['result']['training_reward'],resampled=False)),flush=True)
    return value


def validate_and_recover():
    assert read(ROOT/'protocol.json')==ex.protocol()
    endpoint=ex.Endpoint();checked=0;recovered=[]
    for path in (ROOT/'episodes').glob('*/episode.json'):
        original=read(path);item=original['result']['item'];request=read(path.parent/'turn-000/request.json')
        result=reconstruct(endpoint,item,request['strategy'])
        assert result is not None and result[1]==original
        checked+=1
    for path in (ROOT/'episodes').glob('*/turn-*/bridge/request-*/error.json'):
        episode_dir=path.parents[3]
        if (episode_dir/'episode.json').exists():
            if (episode_dir/'output-limit-recovery.json').exists():
                recovered.append(read(episode_dir/'episode.json')['result'])
            continue
        request=read(episode_dir/'turn-000/request.json')
        # Resolve the private item via the recorded failed batch, not inference.
        matches=[]
        for failure in read(ROOT/'batch-interruption.json')['failures']:
            item=failure['item']
            if identity(item,request['strategy'])[0]==episode_dir:matches.append(item)
        assert len(matches)==1
        result=reconstruct(endpoint,matches[0],request['strategy'])
        assert result is not None and result[2] is not None
        directory,value,evidence=result
        ex.save(directory/'episode.json',value)
        ex.save(directory/'output-limit-recovery.json',dict(evidence=evidence,result=value['result']))
        recovered.append(value['result'])
    report=dict(status='PASS',completed_episodes_replayed_identically=checked,
        recovered_output_limit_episodes=recovered,model_calls=0,frozen_protocol_unchanged=True)
    ex.save(OP/'recovery-audit.json',report);print(json.dumps(report),flush=True)


def install_deadline_override():
    # Save reviewable copies with exactly one operational path substitution each.
    changes=[]
    for module,name,old,new in [
        (tr,'call',"deadline_path=ROOT/'started.json'","deadline_path=ROOT/'operations/resume-20261129/deadline.json'"),
        (ex,'run',"started_path=ROOT/'started.json'","started_path=ROOT/'operations/resume-20261129/deadline.json'")]:
        source=inspect.getsource(getattr(module,name));assert source.count(old)==1
        amended=source.replace(old,new)
        path=OP/f'resumed_{module.__name__}_{name}.py';path.write_text(amended)
        namespace=dict(module.__dict__)
        exec(compile(amended,str(path),'exec'),namespace)
        setattr(module,name,namespace[name])
        changes.append(dict(function=f'{module.__name__}.{name}',before=old,after=new,sha256=sha(path)))
    ex.save(OP/'operational-overrides.json',dict(changes=changes,scientific_parameters_changed=False))


def main():
    validate_and_recover()
    if '--audit' in sys.argv:return
    assert read(OP/'deadline.json')['deadline']>time.time()
    ex.Endpoint.episode=recovered_episode
    install_deadline_override()
    ex.run()


if __name__=='__main__':
    try:main()
    except BaseException as exc:
        ex.save(OP/'interruption.json',dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc()))
        raise
