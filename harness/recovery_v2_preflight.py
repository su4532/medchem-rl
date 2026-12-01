"""Prepare the revised prompt and audit actual SDK wire with offline providers.

No live inference or production launch is implemented here. Bindings are local
to this new isolated process; no frozen source or old experiment is modified.
"""
import argparse
import asyncio
import copy
import json
from pathlib import Path
import shutil

from benchmark import digest,save
import recovery_v2_protocol as protocol
from gap95_run import immutable,history_row
import gap95_sdk
import gap95_cache
import elite8_codex as gpt
import elite8_codex_qwen128 as qwen
from elite8_preflight import qwen_mock
from gap95_preflight import mock_response,next_pair
import elite50_run as prior

HERE=Path(__file__).resolve().parent
OLD=HERE/'elite50-20261126'


def bind():
    home=gpt.require_isolation()
    assert home.name=='elite50-recovery-only-v2', 'Use the new isolated state, never a frozen experiment state'
    for module,names in ((gap95_sdk,('POLICY_INSTRUCTIONS','render_input','tools')),
                         (gap95_cache,('VERSION','POLICY_INSTRUCTIONS','render_input','pieces','tools'))):
        for name in names:setattr(module,name,getattr(protocol,name))
    qwen.qwen.POLICY_INSTRUCTIONS=protocol.POLICY_INSTRUCTIONS
    gpt.VERSION=qwen.VERSION=protocol.VERSION


def source_files():
    return {**prior.sources(),**{str(p):digest(p) for p in (HERE/'recovery_v2_protocol.py',Path(__file__).resolve())}}


def prepare(root):
    root.mkdir(parents=True,exist_ok=True)
    original=prior.load(prior.OLD/'manifest.private.json')['environments']
    additional=prior.load(OLD/'manifest.private.json')['environments']
    rows={**original,**additional};assert len(rows)==50
    config=dict(version=protocol.VERSION,status='prepared_not_launched',environments=rows,
        original10_ids=list(original),additional40_ids=list(additional),
        arms=prior.ARMS,repeats=8,expected_fresh_rollouts=1600,
        objective='Binary recovery of at least one elite within the 5% measurement cap; no assay penalty.',
        endings='Assay cap or no legal candidates; no voluntary STOP. Invalid decisions and complete output-token caps retain their explicit failure classifications; infrastructure interruptions stay unscored.',
        reuse='All model rollouts must be fresh under this protocol. Do not pool cost-shaped historical outcomes.',
        trace_retention='Keep complete original provider requests and responses; replay only measured history and brief decision sentences.',
        launch_authorized_by_this_preparation=False)
    immutable(root/'prepared-manifest.private.json',json.loads(json.dumps(config)))
    if not (root/'runtime/settings.json').exists():
        shutil.copytree(OLD/'runtime',root/'runtime')
        p=root/'runtime/settings.json';settings=prior.load(p)
        save(p,{k:v.replace(str(OLD/'runtime'),str(root/'runtime')) if isinstance(v,str) else v for k,v in settings.items()})
        (root/'runtime/instructions.txt').write_text(protocol.POLICY_INSTRUCTIONS+'\n')
        p=root/'runtime/model-catalog.json';catalog=prior.load(p)
        for model in catalog['models']:
            if model['slug']==qwen.qwen.MODEL:model['base_instructions']=protocol.POLICY_INSTRUCTIONS
        save(p,catalog)
    for name in ('official-chat-template.jinja','template-source.json','official-tokenizer.json'):
        if not (root/name).exists():shutil.copy2(OLD/name,root/name)
    eid='bindingdb_patents_3b2f82645a6bd21d__34aa0b6136e3';ep=protocol.RecoveryEpisode(rows[eid])
    branch=dict(tool='branch',branch_compound_id=220,exact_jumps=2,rationale='Preview choice matching the previously inspected trace.')
    for stage,b in (('branch',None),('selection',branch)):
        value=protocol.public(ep,[],b);save(root/f'{stage}-preview.json',value)
        (root/f'{stage}-preview.txt').write_text(protocol.render_input(value))
        save(root/f'{stage}-tools.json',protocol.tools(stage))
    (root/'PROMPT.txt').write_text(protocol.POLICY_INSTRUCTIONS+'\n\n'+protocol.INSTRUCTIONS+'\n')
    return config


def contracts(rows):
    checks=[]
    for row in rows.values():
        ep=protocol.RecoveryEpisode(row);value=protocol.public(ep,[])
        assert ep.engine.budget==len(ep.pool.nodes)//20-1==row['additional_budget']
        assert ep.metrics()['reward']==float(ep.metrics()['pass_at_5pct'])
        assert 'assay_cost_paid' not in value and 'cost' not in value
        assert 'selected_branch.compound_id' not in protocol.render_input(value)
        assert [t['name'] for t in protocol.tools('branch')]==['branch']
        before=copy.deepcopy(ep.state())
        try:protocol.branch_decision([dict(name='stop',arguments='{"rationale":"Stop early."}')],ep)
        except protocol.InvalidToolCall:pass
        else:raise AssertionError('STOP accepted')
        assert ep.state()==before
    row=min(rows.values(),key=lambda r:r['additional_budget']);ep=protocol.RecoveryEpisode(row)
    initial=protocol.public(ep,[]);best=ep.row['best_exact_pactivity']
    ep.row['best_exact_pactivity']+=10
    assert protocol.public(ep,[])==initial;ep.row['best_exact_pactivity']=best
    start=ep.measured[0];original=copy.deepcopy(ep.pool.nodes[start]['measurement'])
    for offset,expected in ((protocol.EPS,True),(protocol.EPS+1e-6,False)):
        ep.pool.nodes[start]['measurement']['p_activity']=best-offset
        assert ep.metrics()['pass_at_5pct']==expected and ep.metrics()['reward']==float(expected)
    ep.pool.nodes[start]['measurement']=original
    # Success carries no assay-dependent deduction, even after extra measurements.
    ep.pool.nodes[start]['measurement']['p_activity']=best
    b=next_pair(ep);node=ep.candidates(b['branch_compound_id'],b['exact_jumps'])[0]
    before=copy.deepcopy(ep.state())
    try:ep.assay(b['branch_compound_id'],0,ep.node_to_id[node])
    except protocol.InvalidToolCall:pass
    else:raise AssertionError('Invalid jump accepted')
    assert ep.state()==before
    trans=ep.assay(b['branch_compound_id'],b['exact_jumps'],ep.node_to_id[node])
    assert 'cost' not in trans and trans['assays_used']==1 and ep.metrics()['reward']==1.0
    assert ep.termination_reason=='budget_exhausted'
    try:ep.assay(b['branch_compound_id'],b['exact_jumps'],ep.node_to_id[node])
    except protocol.InvalidToolCall:pass
    else:raise AssertionError('Budget exceeded')
    ep.pool.nodes[start]['measurement']=original
    return ['50 budgets include the free start','No cost fields or voluntary STOP',
            'Binary score and exact threefold boundary','No score deduction for additional assays',
            'Hidden optimum does not leak into observations','Invalid actions preserve state; hard budget enforced']


async def audit(root):
    bind();config=prepare(root);hashes=source_files();checks=contracts(config['environments'])
    out=root/'offline-audit';assert not (out/'audit.json').exists()
    row=config['environments']['bindingdb_patents_3b2f82645a6bd21d__34aa0b6136e3'];records=[]
    for arm,model,effort in prior.ARMS:
        ep=protocol.RecoveryEpisode(row);history=[]
        for cycle in range(2):
            branch=None
            for stage in ('branch','selection'):
                value=protocol.public(ep,history,branch);d=out/f'{arm}-{cycle}-{stage}'
                adapter=qwen if arm=='qwen-native' else gpt;mock=qwen_mock if arm=='qwen-native' else mock_response
                response=await adapter.call(root/'runtime',d,value,model,effort=effort,timeout=60,_mock=mock)
                assert prior.load(d/'upstream-wire-request.json')==adapter.transform(prior.load(d/'sdk-wire-request.json'),value,model,effort)
                text=(d/'upstream-wire-request.json').read_text()
                assert all(s not in text for s in ('assay_cost_paid','selected_branch.compound_id','minus additional assays','AGENTS.md','HIDDEN_QWEN_MUST_NOT_REPLAY','OFFLINE_HIDDEN_MUST_NOT_REAPPEAR'))
                if arm=='qwen-native':
                    wire=prior.load(d/'qwen-wire-request.json')
                    assert wire['messages'][1]['content']==protocol.render_input(value)
                    assert [t['function']['name'] for t in wire['tools']]==(['branch'] if stage=='branch' else ['assay'])
                    prior.template_check(root,d)
                assert await adapter.call(root/'runtime',d,value,model,effort=effort,_mock=mock)==response
                if stage=='branch':branch=protocol.branch_decision(response['calls'],ep)
                else:
                    selected=protocol.selection_decision(response['calls'],ep,branch)
                    ep.assay(branch['branch_compound_id'],branch['exact_jumps'],selected['compound_id'])
                    history.append(history_row(branch,selected))
                records.append(dict(arm=arm,cycle=cycle,stage=stage,thread_id=response['thread_id']))
                print(json.dumps(records[-1]),flush=True)
    assert hashes==source_files() and len({r['thread_id'] for r in records})==16
    immutable(out/'audit.json',dict(status='PASS',live_inference_calls=0,production_launched=False,
        source_files=hashes,records=records,checks=checks+['16 actual SDK mock-provider calls across all four conditions',
        'Exact wire inputs, schemas and effort','Qwen official template retains complete input',
        'Fresh threads and saved replay','No global/project instructions or hidden-reasoning replay']))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','audit']);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();root=args.output.resolve()
    if args.action=='audit':asyncio.run(audit(root))
    else:prepare(root)
