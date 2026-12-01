"""Fresh ten-target pilot with the corrected recovery-only protocol."""
from __future__ import annotations
import argparse
import asyncio
import fcntl
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time

from benchmark import digest,save
from gap95_run import immutable
import recovery_v2_protocol as protocol
import recovery_v2_preflight as preflight
import elite8_run as base
import elite8_qwen128_limit as limits
import elite50_run as prior
from elite8_transport_continue import Adapter as GPTAdapter
from elite8_preflight import qwen_mock
from gap95_preflight import mock_response,next_pair

HERE=Path(__file__).resolve().parent
PREPARED=HERE/'elite50-recovery-only-v2'
ARMS=base.ARMS
VERSION='elite10-recovery-only-v2'


def bind():
    preflight.bind()
    for module in (base,limits,prior):
        if hasattr(module,'GapEpisode'):module.GapEpisode=protocol.RecoveryEpisode
        if hasattr(module,'public'):module.public=protocol.public
    for name in ('render_input','branch_decision','selection_decision'):
        setattr(base,name,getattr(protocol,name))


def sources():
    return {**preflight.source_files(),str(Path(__file__).resolve()):digest(__file__)}


def prepare(root):
    root.mkdir(parents=True,exist_ok=True)
    rows=prior.load(prior.OLD/'manifest.private.json')['environments'];assert len(rows)==10
    manifest=dict(version=VERSION,protocol=protocol.VERSION,environments=rows,repeats=8,expected_episodes=320,
        arms=[dict(arm=a,model=m,effort='native thinking' if a=='qwen-native' else e) for a,m,e in ARMS],
        selection='The same ten original pilot targets, source files, ID mappings and starting compounds; all new model calls.',
        objective='Recover at least one exact-valued elite within floor(0.05*N) total measurements including the free start. Binary reward; no assay penalty or early-stopping bonus.',
        endings='No voluntary STOP. Exhaust the assay allowance or legal candidates. Invalid-call endings retain recovery already achieved.',
        output_limit_policy='A complete provider length finish at the configured output cap ends that rollout. Score elite recovery in previously committed assays; no hit is failure and a prior hit stays successful. Incomplete/network streams remain interruptions.',
        qwen_output_token_limit=131072,context_window_qwen=262144,
        history='Fresh SDK thread for each stage. Replay measured structures/results and brief prospective decision sentences only.',
        raw_evidence='Keep original provider request bodies, raw response streams, assembled responses and SDK receipts, including provider-returned reasoning.',
        pass_at_8='Fraction of ten targets with at least one elite hit across eight independent rollouts.',
        uncertainty='95% paired target bootstrap, 10000 resamples, seed 2026112601.',
        old_outcomes_reused=False)
    immutable(root/'manifest.private.json',manifest)
    proofs={eid:prior.feasibility(row) for eid,row in rows.items()}
    assert all(x['feasible'] for x in proofs.values())
    immutable(root/'budget-feasibility.private.json',dict(status='PASS',rows=proofs,private_oracle_only=True))
    if not (root/'runtime/settings.json').exists():
        shutil.copytree(PREPARED/'runtime',root/'runtime')
        p=root/'runtime/settings.json';settings=prior.load(p)
        save(p,{k:v.replace(str(PREPARED/'runtime'),str(root/'runtime')) if isinstance(v,str) else v for k,v in settings.items()})
    for name in ('official-chat-template.jinja','template-source.json','official-tokenizer.json','PROMPT.txt','branch-preview.txt','selection-preview.txt'):
        if not (root/name).exists():shutil.copy2(PREPARED/name,root/name)
    return manifest


def check_input(root,directory,reported):
    script='''import json,sys
from pathlib import Path
from tokenizers import Tokenizer
sys.path.insert(0,sys.argv[1])
from elite8_template_check import render
r,d=map(Path,sys.argv[2:4]);wire=json.loads((d/'qwen-wire-request.json').read_text())
text=render((r/'official-chat-template.jinja').read_text(),wire)
assert [m['role'] for m in wire['messages']]==['system','user']
assert all(m['content'] in text for m in wire['messages'])
n=len(Tokenizer.from_file(str(r/'official-tokenizer.json')).encode(text,add_special_tokens=False).ids)
actual=int(sys.argv[4]);assert abs(n-actual)<=32,(n,actual)
print(json.dumps({'status':'PASS','expected_input_tokens':n,'reported_input_tokens':actual,'full_public_text':True}))'''
    result=subprocess.run(['/opt/anaconda3/bin/python3','-c',script,str(HERE),str(root),str(directory),str(reported)],
                          capture_output=True,text=True,check=True)
    checked=json.loads(result.stdout);checked['request_sha256']=digest(directory/'qwen-wire-request.json')
    immutable(directory/'input-delivery-validation.json',checked)
    return checked


class Adapter:
    def __init__(self,root):self.root=root;self.gpt=GPTAdapter(root)
    async def call(self,runtime,directory,value,model,*args,**kwargs):
        adapter=preflight.qwen if model==preflight.qwen.qwen.MODEL else self.gpt
        response=await adapter.call(runtime,directory,value,model,*args,**kwargs)
        if model==preflight.qwen.qwen.MODEL and kwargs.get('_mock') is None:
            await asyncio.to_thread(check_input,self.root,Path(directory),response['token_usage']['last']['inputTokens'])
        return response


async def audit(root,live=False):
    bind();manifest=prepare(root);hashes=sources()
    prompt_audit=prior.load(PREPARED/'offline-audit/audit.json')
    assert prompt_audit['status']=='PASS' and prompt_audit['source_files']==preflight.source_files()
    out=root/('live-audit' if live else 'offline-audit');assert not (out/'audit.json').exists()
    if live:
        panel=prior.load(prior.PANEL)['environments']
        row=next(r for r in panel.values() if r['target']=='Galectin-1')
        ep=protocol.RecoveryEpisode(row);branch=None;records=[]
        for stage in ('branch','selection'):
            value=protocol.public(ep,[],branch);d=out/stage
            response=await Adapter(root).call(root/'runtime',d,value,ARMS[2][1],effort='high')
            if stage=='branch':branch=protocol.branch_decision(response['calls'],ep)
            else:
                selected=protocol.selection_decision(response['calls'],ep,branch)
                ep.assay(branch['branch_compound_id'],branch['exact_jumps'],selected['compound_id'])
            records.append(dict(stage=stage,thread_id=response['thread_id'],input_delivery=prior.load(d/'input-delivery-validation.json')))
            print(json.dumps(records[-1]),flush=True)
    else:
        checks=preflight.contracts(manifest['environments']);records=[]
        row=min(manifest['environments'].values(),key=lambda r:r['additional_budget'])
        testroot=out/'episode-test';testroot.mkdir(parents=True,exist_ok=True)
        if not (testroot/'runtime').exists():(testroot/'runtime').symlink_to(root/'runtime',target_is_directory=True)
        immutable(testroot/'manifest.private.json',dict(environments={row['environment_id']:row}))
        class MockAdapter:
            async def call(self,runtime,directory,value,model,**kwargs):
                q=model==preflight.qwen.qwen.MODEL
                return await (preflight.qwen if q else preflight.gpt).call(runtime,directory,value,model,
                    timeout=60,_mock=qwen_mock if q else mock_response,**kwargs)
        base.codex=MockAdapter()
        for arm in ARMS:
            result=await base.episode(testroot,row,arm,1)
            assert result['metrics']['additional_assays']==row['additional_budget']
            assert result['metrics']['reward']==float(result['pass'])
            assert result['metrics']['termination_reason']=='budget_exhausted'
            records.append(dict(arm=arm[0],status=result['status'],assays=result['metrics']['additional_assays'],binary_score=result['metrics']['reward']))
            print(json.dumps(records[-1]),flush=True)
        base.verify(testroot)
        cap_tests=await prior.cap_contract_checks(root)
        save(out/'contract-checks.json',dict(checks=checks,cap_tests=cap_tests))
        # Reporting must require all 8 repeats for every target and reject duplicate keys.
        fake=[dict(arm=a,environment_id=eid,repeat=rep,**{'pass':i==0 and rep==8},status='complete',
              metrics=dict(termination_reason='budget_exhausted'),usages=[])
              for a,_,_ in ARMS for i,eid in enumerate(manifest['environments']) for rep in range(1,9)]
        full=prior.summarize(manifest['environments'],fake)
        assert full['completed']==320 and all(x['pass_at_8']==.1 for x in full['summary'])
        assert prior.summarize(manifest['environments'],fake[:-1])['summary'][-1]['pass_at_8'] is None
        try:prior.summarize(manifest['environments'],fake+[fake[0]])
        except AssertionError:pass
        else:raise AssertionError('Duplicate episode accepted')
    assert hashes==sources()
    immutable(out/'audit.json',dict(status='PASS',source_files=hashes,live=live,records=records,
        preceding_prompt_audit_sha256=digest(PREPARED/'offline-audit/audit.json')))


def report(root,final=False):
    rows=prior.load(root/'manifest.private.json')['environments']
    results=[prior.load(p) for p in sorted((root/'episodes').glob('*/*/*/evaluation.private.json'))]
    result=prior.summarize(rows,results)
    result.update(version=VERSION,objective='Binary elite recovery; no assay penalty; no voluntary STOP',old_outcomes_reused=False)
    if final:result['uncertainty']=prior.uncertainty(result)
    baseline=prior.load(prior.OLD.parent/'elite50-20261126/random-baseline-summary.json')
    result['random_baseline']=dict(pass_at_8=baseline['pass_at_8']['original10'],trials_per_target=2048,
        policy='Uniform legal branch/distance pair, then uniform unmeasured endpoint; full allowance; no STOP.',
        source_sha256=digest(prior.OLD.parent/'elite50-20261126/random-baseline-summary.json'))
    save(root/'summary.json',result)
    lines=['RECOVERY-ONLY PILOT — 10 TARGETS',
        'Four conditions; eight fresh rollouts each; no outcomes reused from cost-shaped runs.',
        'Success = at least one exact compound within 3x of the hidden pool-wide best exact potency.',
        'Hard allowance floor(0.05*N) includes the free start; no assay penalty or voluntary STOP.',
        'Exact graph gaps 1/2/3; measured-history and decision-sentence replay; full provider traces retained.',
        'Qwen uses native thinking and a 131072-token output cap. Completed caps score recovery already achieved; network interruptions stay unscored.',
        f"Status: {result['status']}; {result['completed']}/320 scored rollouts.",'',
        'Condition | Completed | Hit rollouts | Pass@8 bounds | Output-cap endings | Cached input']
    for r in result['summary']:
        cache=r['cached_input_tokens']/r['input_tokens'] if r['input_tokens'] else 0
        lines.append(f"{r['arm']} | {r['completed']}/80 | {r['rollout_successes']} | {r['pass_at_8_lower']:.0%}–{r['pass_at_8_upper']:.0%} | {r['output_limit_endings']} | {cache:.1%}")
    lines += ['',f"Matched random full-budget pass@8: {result['random_baseline']['pass_at_8']:.2%} (2048 rollouts/target)."]
    if result.get('uncertainty',{}).get('status')=='identified':
        lines.append('95% target-bootstrap intervals: '+json.dumps(result['uncertainty']['condition_95ci']))
    (root/'REPORT.txt').write_text('\n'.join(lines)+'\n')
    return result


def freeze(root):
    bind();now=sources()
    for name in ('offline-audit','live-audit'):
        checked=prior.load(root/name/'audit.json');assert checked['status']=='PASS' and checked['source_files']==now
    config=dict(version=VERSION,source_files=now,manifest_sha256=digest(root/'manifest.private.json'),
        audits={n:digest(root/n/'audit.json') for n in ('offline-audit','live-audit')},
        runtime_files={str(p.relative_to(root)):digest(p) for p in sorted((root/'runtime').rglob('*')) if p.is_file()},
        template_files={n:digest(root/n) for n in ('official-chat-template.jinja','template-source.json','official-tokenizer.json')},
        sdk_version=importlib.metadata.version('openai-codex'),sdk_executable_sha256=digest(preflight.gpt.sdk.base.sdk.executable()),
        codex_state=str(preflight.gpt.require_isolation()),expected_episodes=320,concurrency={'codex':12,'qwen':4},
        schedule='target, condition, repeat; independent provider queues',
        output_limit_policy=prior.load(root/'manifest.private.json')['output_limit_policy'])
    immutable(root/'configuration.json',config)
    for path,h in now.items():
        dest=root/'source'/Path(path).relative_to(HERE.parent);dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():shutil.copy2(path,dest)
        assert digest(dest)==h


async def run(root):
    freeze(root);lock=(root/'controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    rows=prior.load(root/'manifest.private.json')['environments'];base.codex=Adapter(root)
    queues={k:asyncio.Queue() for k in ('codex','qwen')};holds={k:asyncio.Event() for k in queues}
    for row in rows.values():
        for arm in ARMS:
            for rep in range(1,9):
                if not (root/'episodes'/arm[0]/f'repeat-{rep}'/row['environment_id']/'evaluation.private.json').exists():
                    queues['qwen' if arm[0]=='qwen-native' else 'codex'].put_nowait((row,arm,rep))
    save(root/'controller.json',dict(pid=os.getpid(),started_at_unix=time.time(),queued={k:q.qsize() for k,q in queues.items()}))
    report(root)
    async def worker(provider):
        queue=queues[provider]
        while not queue.empty() and not holds[provider].is_set():
            row,arm,rep=queue.get_nowait();folder=root/'episodes'/arm[0]/f'repeat-{rep}'/row['environment_id']
            try:
                try:result=await base.episode(root,row,arm,rep)
                except Exception as original:
                    if provider!='qwen':raise
                    try:result,evidence=limits.inspect_limit(root,folder)
                    except Exception:raise original
                    await asyncio.to_thread(check_input,root,Path(evidence['failed_stage']),result['usages'][-1]['inputTokens'])
                    evidence.update(protocol=VERSION,predeclared_policy_sha256=digest(root/'configuration.json'))
                    immutable(folder/'output-limit-adjudication.json',evidence)
                    immutable(folder/'evaluation.private.json',result)
                assert result['metrics']['reward']==float(result['pass'])
                print(json.dumps(dict(arm=arm[0],target=row['target'],repeat=rep,passed=result['pass'],assays=result['metrics']['additional_assays'],ending=result.get('terminal_cause',result['metrics']['termination_reason']))),flush=True)
            except Exception as error:
                holds[provider].set();save(folder/'infrastructure-interruption.json',dict(type=type(error).__name__,message=str(error),time=time.time()))
                print('INFRASTRUCTURE HOLD',provider,type(error).__name__,str(error),flush=True)
            report(root)
    await asyncio.gather(*(worker('codex') for _ in range(12)),*(worker('qwen') for _ in range(4)))
    base.verify(root);report(root,final=True)
    save(root/'controller-finished.json',dict(held={k:v.is_set() for k,v in holds.items()},remaining={k:q.qsize() for k,q in queues.items()},finished_at_unix=time.time()))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['audit','live-audit','freeze','run','report','verify']);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();root=a.output.resolve()
    if a.action in ('audit','live-audit'):asyncio.run(audit(root,a.action=='live-audit'))
    elif a.action=='run':asyncio.run(run(root))
    elif a.action=='freeze':freeze(root)
    elif a.action=='verify':bind();print(base.verify(root))
    else:print(json.dumps(report(root,final=True)))
