"""Offline contract/wire audit, then live evolving-prefix cache gate."""
import argparse
import asyncio
import copy
import json
import math
from pathlib import Path
import shutil
from benchmark import save,digest
import gap95_codex as codex
from gap95_protocol import GapEpisode,EPS,public,pieces,render_input,branch_decision,selection_decision,InvalidToolCall
from gap95_cache import transform,cache_key
from gap95_run import sources,history_row,immutable

HERE=Path(__file__).resolve().parent
MODELS=('gpt-6-astra','gpt-6-luna')


def next_pair(ep):
    option=ep.branch_options()[0]
    return dict(tool='branch',branch_compound_id=option['compound_id'],
                exact_jumps=max(option['available_exact_jumps']),rationale='Unscored transport fixture: explore this legal shell.')


def fixture(panel):
    # A held-out panel environment, with real legal measured history. The audit
    # checks evolving prefixes, not repeated identical requests or score outcomes.
    rows=list(panel['environments'].values())
    row=max((r for r in rows if r['environment_id'] not in panel['pilot_ids'] and r['additional_budget']>=12),
            key=lambda r:len(json.dumps(r['public_context'])))
    ep=GapEpisode(row);history=[];states=[]
    for step in range(9):
        branch=next_pair(ep)
        if step>=6:
            states.append((public(ep,history),public(ep,history,branch)))
        node=ep.candidates(branch['branch_compound_id'],branch['exact_jumps'])[0]
        choice=dict(tool='assay',compound_id=ep.node_to_id[node],rationale='Unscored transport fixture: assay one legal endpoint.')
        ep.assay(branch['branch_compound_id'],branch['exact_jumps'],choice['compound_id'])
        history.append(history_row(branch,choice))
    return row,states


def mock_response(body):
    final=[x for x in body['input'] if x.get('role')=='developer'][-1]['content'][0]['text']
    state=json.loads(final.split('Current stage and state:\n',1)[1])
    if state['stage']=='branch':
        opt=state['branch_options'][0];name='branch'
        args=dict(branch_compound_id=opt['compound_id'],exact_jumps=max(opt['available_exact_jumps']),rationale='Offline legal branch.')
    else:name='assay';args=dict(compound_id=state['available_choices'][0]['id'],rationale='Offline legal endpoint.')
    call=dict(type='function_call',id='fc_mock',call_id='call_mock',name=name,namespace='medchem',arguments=json.dumps(args),status='completed')
    reason=dict(type='reasoning',id='rs_mock',summary=[],encrypted_content='OFFLINE_HIDDEN_MUST_NOT_REAPPEAR')
    response=dict(id='resp_mock',object='response',status='completed',model=body['model'],output=[reason,call],
        usage=dict(input_tokens=2000,output_tokens=30,total_tokens=2030,input_tokens_details=dict(cached_tokens=0),
                   output_tokens_details=dict(reasoning_tokens=10)))
    events=[dict(type='response.created',response=dict(response,status='in_progress',output=[]))]
    for index,item in enumerate(response['output']):
        events.extend([dict(type='response.output_item.added',output_index=index,item=item),
                       dict(type='response.output_item.done',output_index=index,item=item)])
    events.append(dict(type='response.completed',response=response))
    return ''.join('data: '+json.dumps(e)+'\n\n' for e in events).encode()


def contract_checks(panel,pilot):
    rows=list(panel['environments'].values());assert len(rows)==120
    assert len({r['provenance_group'] for r in rows})==120
    assert sum(r['stratum']=='gap95' for r in rows)==100
    for row in rows:
        data=json.loads(Path(row['path']).read_text());assert digest(row['path'])==row['sha256']
        vals=[n['measurement'].get('p_activity') for n in data['nodes']]
        assert max(v for v in vals if v is not None)==row['best_exact_pactivity']
        upper=sorted(n['measurement'].get('p_activity') if n['measurement'].get('p_activity') is not None else
            n['measurement'].get('p_activity_upper',math.inf) if n['measurement'].get('p_activity_upper') is not None else math.inf for n in data['nodes'])
        if row['stratum']=='gap95':
            assert upper[-1]<=row['best_exact_pactivity']+1e-10
            assert row['best_exact_pactivity']-upper[math.ceil(.95*len(upper)-1e-12)-1]>EPS+1e-10
        assert row['total_budget']==row['nodes']//20 and row['additional_budget']==row['total_budget']-1
    assert len(pilot['environments'])==12 and sum(r['stratum']=='gap95' for r in pilot['environments'].values())==10
    row=min(pilot['environments'].values(),key=lambda r:r['additional_budget'])
    ep=GapEpisode(row);before=public(ep,[]);state=copy.deepcopy(ep.state());branch=next_pair(ep)
    options=ep.candidates(branch['branch_compound_id'],branch['exact_jumps']);source=ep.id_to_node[branch['branch_compound_id']]
    # Independent shortest-path calculation, including intermediate nodes.
    dist={source:0};queue=[source]
    for node in queue:
        for other in ep.pool.adjacency[node]:
            if other not in dist:dist[other]=dist[node]+1;queue.append(other)
    assert set(options)=={n for n,d in dist.items() if d==branch['exact_jumps'] and n not in ep.measured}
    for args in ((True,1,1),(branch['branch_compound_id'],0,1),
                 (branch['branch_compound_id'],branch['exact_jumps'],branch['branch_compound_id'])):
        try:ep.assay(*args)
        except InvalidToolCall:pass
        else:raise AssertionError('Invalid assay accepted')
        assert ep.state()==state
    # Changing all private labels and evaluator optimum cannot change public state.
    private=ep.row['best_exact_pactivity'];ep.row['best_exact_pactivity']+=10
    old={n:copy.deepcopy(ep.pool.nodes[n]['measurement']) for n in ep.pool.nodes if n not in ep.measured}
    for n in old:ep.pool.nodes[n]['measurement']={'p_activity':42.123456789}
    assert before==public(ep,[])
    for n,m in old.items():ep.pool.nodes[n]['measurement']=m
    ep.row['best_exact_pactivity']=private
    cid=ep.node_to_id[options[0]];ep.assay(branch['branch_compound_id'],branch['exact_jumps'],cid)
    assert ep.engine.query_count==1 and len(ep.measured)==2
    assert ep.metrics()['reward']==float(ep.metrics()['success'])-1/row['nodes']
    assert ep.termination_reason=='budget_exhausted'
    try:ep.assay(branch['branch_compound_id'],branch['exact_jumps'],cid)
    except InvalidToolCall:pass
    else:raise AssertionError('Budget ignored')
    # Threefold boundary, exact only, free-start success, and censor exclusion.
    test=GapEpisode(row);s=test.measured[0];original=copy.deepcopy(test.pool.nodes[s]['measurement'])
    for delta,expected in ((EPS,True),(EPS+1e-6,False),(EPS-1e-6,True)):
        test.pool.nodes[s]['measurement']['p_activity']=row['best_exact_pactivity']-delta
        assert test.metrics()['success']==expected
    test.pool.nodes[s]['measurement']=original
    return ['120 independent groups; 100 strict all-bound P95 gaps; pilot 10+2',
        'budget includes free start; invalid/repeated/over-budget actions rejected without charge',
        'independent shortest-path endpoint verification; intermediates unmeasured',
        'private label/optimum perturbation cannot alter model observation',
        'threefold recovery boundary; normalized terminal reward']


async def audit(run,live):
    codex.require_isolation();run.mkdir(parents=True,exist_ok=True)
    panel=json.loads((HERE/'gap95-panel-20261122/manifest.private.json').read_text())
    pilot=json.loads((HERE/'gap95-panel-20261122/pilot-manifest.private.json').read_text())
    immutable(run/'pilot-manifest.private.json',pilot)
    out=run/('live-cache' if live else 'offline-audit')
    out.mkdir(exist_ok=True)
    if (out/('cache-audit.json' if live else 'audit.json')).exists():raise RuntimeError('Audit already complete')
    hashes=sources();immutable(out/'sources.json',hashes)
    if not live:codex.prepare_runtime(run/'runtime')
    else:
        previous=json.loads((run/'offline-audit/audit.json').read_text())
        assert previous['status']=='PASS' and previous['source_files']==hashes
    checks=contract_checks(panel,pilot)
    row,states=fixture(panel);reports=[]
    for model in MODELS:
        for stage_index,stage in enumerate(('branch','selection')):
            ids=[];keys=[]
            for step,pair in enumerate(states):
                value=pair[stage_index];directory=out/f'{model}-{stage}-{step}'
                immutable(directory/'public.json',value)
                response=await codex.call(run/'runtime',directory,value,model,timeout=900 if live else 45,
                                          effort='high',_mock=None if live else mock_response)
                wire=json.loads((directory/'upstream-wire-request.json').read_text())
                original=json.loads((directory/'sdk-wire-request.json').read_text())
                assert wire==transform(original,value,model,'high')
                messages=[x for x in wire['input'] if x.get('type')=='message'][1:]
                assert ''.join(x['content'][0]['text'] for x in messages)==render_input(value)
                assert all(x['role']=='user' for x in messages[:-1]) and messages[-1]['role']=='developer'
                assert 'OFFLINE_HIDDEN_MUST_NOT_REAPPEAR' not in json.dumps(wire)
                assert 'AGENTS.md' not in json.dumps(wire) and not wire.get('previous_response_id')
                if step:assert pieces(states[step-1][stage_index])[:-1]==pieces(value)[:-2]
                replay=await codex.call(run/'runtime',directory,value,model,effort='high',_mock=None if live else mock_response)
                assert replay==response
                ids.append(response['thread_id']);keys.append(wire['prompt_cache_key'])
                reports.append(dict(model=model,stage=stage,step=step,usage=response['token_usage']['last'],
                    thread_id=response['thread_id'],cache_key=wire['prompt_cache_key'],calls=response['calls']))
                save(out/'progress.json',reports)
                print(json.dumps({k:v for k,v in reports[-1].items() if k!='calls'}),flush=True)
            assert len(set(ids))==3 and len(set(keys))==1
    if not live:
        sample=states[0][0];original=json.loads((out/'gpt-6-astra-branch-0/sdk-wire-request.json').read_text())
        for case in ('history','developer','model','continuation','tools'):
            bad=copy.deepcopy(original)
            if case=='history':bad['input'].append(dict(type='reasoning',encrypted_content='PRIVATE'))
            elif case=='developer':next(x for x in bad['input'] if x.get('role')=='developer' and x.get('type')=='message')['content'][0]['text']+=' AGENTS'
            elif case=='model':bad['model']='wrong-model'
            elif case=='tools':bad['tools']=[{'name':'shell'}]
            else:bad['previous_response_id']='hidden'
            try:transform(bad,sample,'gpt-6-astra','high')
            except ValueError:pass
            else:raise AssertionError(case)
    verified=not live or all(any(r['usage']['cachedInputTokens']>0 for r in reports
        if r['model']==model and r['stage']==stage and r['step']>0) for model in MODELS for stage in ('branch','selection'))
    assert hashes==sources()
    result=dict(status='PASS' if verified else 'FAIL',live=live,source_files=hashes,reports=reports,
        fixture_environment=row['environment_id'],fixture='Unscored held-out panel environment, consecutive legal states after 6-8 assays.',
        checks=checks+['official SDK wire isolated; fresh threads; stage tools; high effort; evolving stable prefix; local replay without new calls'],
        live_cache_hits_verified=live and verified,live_inference_calls=12 if live else 0)
    save(out/('cache-audit.json' if live else 'audit.json'),result)
    print(json.dumps(dict(status=result['status'],live=live,calls=len(reports))),flush=True)
    assert verified,'Live cache gate failed'


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--live',action='store_true')
    args=p.parse_args();asyncio.run(audit(args.output.resolve(),args.live))
