"""Real-SDK offline wire audit and adversarial contract checks; no model inference."""
import argparse
import asyncio
import copy
import json
from pathlib import Path

from benchmark import save
from gap95_preflight import contract_checks, fixture, mock_response, next_pair
from gap95_protocol import GapEpisode, public, branch_decision, selection_decision
from elite8_codex import transform
from gap95_run import history_row
from elite8_run import ARMS, HERE, prepare, sources, summarize
import elite8_codex as codex


def qwen_mock(wire):
    state=json.loads(wire['messages'][-1]['content'].split('Current stage and state:\n',1)[1])
    if state['stage']=='branch':
        option=state['branch_options'][0];name='branch'
        args=dict(branch_compound_id=option['compound_id'],exact_jumps=max(option['available_exact_jumps']),rationale='Offline branch sentence.')
    else:
        name='assay';args=dict(compound_id=state['available_choices'][0]['id'],rationale='Offline assay sentence.')
    arguments=json.dumps(args); midpoint=len(arguments)//2
    chunks=[dict(model=codex.qwen.MODEL,choices=[dict(index=0,delta=dict(role='assistant',
        reasoning_content='HIDDEN_QWEN_MUST_NOT_REPLAY',tool_calls=[dict(index=0,id='qwen_mock',type='function',
        function=dict(name=name,arguments=arguments[:midpoint]))]),finish_reason=None)]),
        dict(model=codex.qwen.MODEL,choices=[dict(index=0,delta=dict(tool_calls=[dict(index=0,function=dict(arguments=arguments[midpoint:]))]),finish_reason='tool_calls')],
             usage=dict(prompt_tokens=2000,completion_tokens=40,total_tokens=2040))]
    return ''.join('data: '+json.dumps(x)+'\n\n' for x in chunks)+'data: [DONE]\n\n'


async def audit(run):
    codex.require_isolation();manifest=prepare(run);hashes=sources();out=run/'offline-audit'
    assert not (out/'audit.json').exists(),'Use a fresh audit directory'
    panel=json.loads((HERE/'gap95-panel-20261122/manifest.private.json').read_text())
    pilot=json.loads((HERE/'gap95-panel-20261122/pilot-manifest.private.json').read_text())
    checks=contract_checks(panel,pilot)
    row,_=fixture(panel);reports=[]
    for arm,model,effort in ARMS:
        ep=GapEpisode(row);history=[];ids=[]
        for step in range(2):
            branch=None
            for stage in ('branch','selection'):
                value=public(ep,history,branch);directory=out/f'{arm}-{stage}-{step}'
                response=await codex.call(run/'runtime',directory,value,model,timeout=60,
                    effort=effort,_mock=qwen_mock if arm=='qwen-native' else mock_response)
                original=json.loads((directory/'sdk-wire-request.json').read_text())
                wire=json.loads((directory/'upstream-wire-request.json').read_text())
                assert wire==transform(original,value,model,effort)
                assert original['reasoning']['effort']==effort and original['model']==model
                assert all(marker not in json.dumps(wire) for marker in
                    ('AGENTS.md','HIDDEN_QWEN_MUST_NOT_REPLAY','OFFLINE_HIDDEN_MUST_NOT_REAPPEAR'))
                assert not wire.get('previous_response_id')
                if arm=='qwen-native':
                    chat=json.loads((directory/'qwen-wire-request.json').read_text())
                    assert chat==codex.qwen.payload(wire)
                    assert 'reasoning_effort' not in chat and 'enable_thinking' not in chat
                    assert chat['max_tokens']==65536
                    assert [t['function']['name'] for t in chat['tools']]==(['branch','stop'] if stage=='branch' else ['assay'])
                replay=await codex.call(run/'runtime',directory,value,model,effort=effort,
                    _mock=qwen_mock if arm=='qwen-native' else mock_response)
                assert replay==response
                ids.append(response['thread_id'])
                if stage=='branch':branch=branch_decision(response['calls'],ep)
                else:
                    selected=selection_decision(response['calls'],ep,branch)
                    ep.assay(branch['branch_compound_id'],branch['exact_jumps'],selected['compound_id'])
                    history.append(history_row(branch,selected))
                reports.append(dict(arm=arm,stage=stage,step=step,thread_id=response['thread_id']))
                print(json.dumps(reports[-1]),flush=True)
        assert len(set(ids))==4
    sample=public(GapEpisode(row),[])
    original=json.loads((out/'astra-low-branch-0/sdk-wire-request.json').read_text())
    for case in ('reasoning','developer','tools','model','effort','continuation'):
        bad=copy.deepcopy(original)
        if case=='reasoning':bad['input'].append(dict(type='reasoning',encrypted_content='PRIVATE'))
        elif case=='developer':next(x for x in bad['input'] if x.get('type')=='message' and x.get('role')=='developer')['content'][0]['text']+=' AGENTS'
        elif case=='tools':bad['tools']=[dict(name='shell')]
        elif case=='model':bad['model']='wrong'
        elif case=='effort':bad['reasoning']['effort']='high'
        else:bad['previous_response_id']='previous'
        try:transform(bad,sample,'gpt-6-astra','low')
        except ValueError:pass
        else:raise AssertionError(case)
    # A target with one hit in eight passes; missing trials must not become zeros or final pass@8.
    rows=manifest['environments'];records=[]
    for a,_,_ in ARMS:
        for i,eid in enumerate(rows):
            for rep in range(1,9):
                records.append(dict(arm=a,environment_id=eid,repeat=rep,**{'pass':i==0 and rep==8},
                                    status='complete',usages=[],metrics=dict(termination_reason='budget_exhausted')))
    final=summarize(rows,records)
    assert final['status']=='complete' and all(r['pass_at_8']==.1 and r['rollout_successes']==1 for r in final['summary'])
    partial=summarize(rows,records[:-1]);assert partial['status']=='incomplete'
    assert partial['summary'][-1]['pass_at_8'] is None
    try:summarize(rows,records+[records[0]])
    except AssertionError:pass
    else:raise AssertionError('Duplicate trial accepted')
    text=qwen_mock(json.loads((out/'qwen-native-branch-0/qwen-wire-request.json').read_text()))
    for malformed in (text.replace('data: [DONE]',''),text.replace('"tool_calls"}], "usage"','"length"}], "usage"')):
        if malformed==text:continue
        try:codex.qwen.assemble(malformed)
        except ValueError:pass
        else:raise AssertionError('Incomplete stream accepted')
    assert hashes==sources()
    save(out/'audit.json',dict(status='PASS',source_files=hashes,live_inference_calls=0,reports=reports,
        checks=checks+['Four conditions, both stages, two evolving states through actual SDK',
            'Qwen native tools and segmented SSE assembly','Only rationale history replayed; no AGENTS or hidden reasoning',
            'Immutable cache replay; unique fresh threads','Pass@8 target aggregation; missing and duplicate trial controls']))
    print('PASS: 16 SDK wire generations; no live inference',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    asyncio.run(audit(p.parse_args().output.resolve()))
