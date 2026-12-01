"""Fresh corrected Qwen condition and valid-condition comparison reporting."""
import argparse
import asyncio
import fcntl
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

from benchmark import digest,save
import elite8_run as base
import elite8_codex_qwen128 as transport
from elite8_preflight import qwen_mock
from gap95_preflight import next_pair
from gap95_protocol import GapEpisode,public,branch_decision,selection_decision,render_input
from gap95_run import immutable,history_row

HERE=Path(__file__).resolve().parent
OLD=HERE/'elite8-20261126'
COMPARISON=HERE/'elite8-comparison-qwen128-20261126'
ARM=('qwen-native',transport.qwen.MODEL,'high')
# Only this new executor changes which adapter the unchanged episode loop calls.
base.codex=transport


def sources():
    extra=[Path(__file__),HERE/'elite8_codex_qwen128.py',HERE/'elite8_qwen128.py',HERE/'elite8_template_check.py']
    return {**base.sources(),**{str(p.resolve()):digest(p) for p in extra}}


def prepare(root):
    root.mkdir(parents=True,exist_ok=True)
    src=json.loads((OLD/'manifest.private.json').read_text())
    manifest={**src,'version':transport.VERSION,'arms':[src['arms'][2]],'expected_episodes':80,
        'correction':'One initial system policy, then one user message containing ALL original task, measured history, state, candidates and feedback.',
        'superseded_qwen_root':str(OLD),'fresh_qwen_rollouts':80,'gpt_condition_root':str(OLD),'qwen_output_token_limit':131072,
        'user_request':'Start a fresh Qwen condition with a larger output limit',
        'superseded_corrected_64k_root':str(HERE/'elite8-qwen-corrected-20261126')}
    immutable(root/'manifest.private.json',manifest)
    if not (root/'runtime/settings.json').exists():
        shutil.copytree(OLD/'runtime',root/'runtime')
        path=root/'runtime/settings.json';settings=json.loads(path.read_text())
        for key,value in settings.items():
            if isinstance(value,str):settings[key]=value.replace(str(OLD/'runtime'),str(root/'runtime'))
        save(path,settings)
        catalog_path=root/'runtime/model-catalog.json';catalog=json.loads(catalog_path.read_text())
        for model in catalog['models']:
            if model['slug']==ARM[1]:model.update(context_window=262144,max_context_window=262144)
        save(catalog_path,catalog)
    return manifest


def template_check(root,directory):
    meta=json.loads((root/'template-source.json').read_text())
    assert digest(root/'official-chat-template.jinja')==meta['sha256']
    result=subprocess.run([meta['renderer_python'],str(HERE/'elite8_template_check.py'),
        '--template',str(root/'official-chat-template.jinja'),'--wire',str(directory/'qwen-wire-request.json'),
        '--output',str(directory/'template-rendered.private.txt')],check=True,capture_output=True,text=True)
    checked=json.loads(result.stdout)
    assert checked['status']=='PASS'
    return checked


def fixture():
    panel=json.loads((HERE/'gap95-panel-20261122/manifest.private.json').read_text())
    row=min((r for eid,r in panel['environments'].items() if eid not in panel['pilot_ids'] and r['additional_budget']>=2),key=lambda r:r['nodes'])
    return row


async def audit(root,live=False):
    transport.require_isolation();prepare(root);hashes=sources()
    out=root/('live-audit' if live else 'offline-audit');assert not (out/'audit.json').exists()
    ep=GapEpisode(fixture());history=[];records=[]
    for step in range(1 if live else 2):
        branch=next_pair(ep)
        for stage in ('branch','selection'):
            value=public(ep,history,None if stage=='branch' else branch)
            folder=out/f'{stage}-{step}'
            response=await transport.call(root/'runtime',folder,value,ARM[1],effort='high',
                timeout=7250 if live else 60,_mock=None if live else qwen_mock)
            wire=json.loads((folder/'qwen-wire-request.json').read_text())
            assert wire['max_tokens']==131072
            assert [m['role'] for m in wire['messages']]==['system','user']
            assert wire['messages'][1]['content']==render_input(value)
            assert all(x not in json.dumps(wire) for x in ['AGENTS.md','HIDDEN_QWEN_MUST_NOT_REPLAY'])
            checked=template_check(root,folder)
            if stage=='branch':
                decision=branch_decision(response['calls'],ep)
                if decision['tool']=='branch':branch=decision
            else:
                decision=selection_decision(response['calls'],ep,branch)
                ep.assay(branch['branch_compound_id'],branch['exact_jumps'],decision['compound_id'])
                history.append(history_row(branch,decision))
            records.append(dict(stage=stage,step=step,thread_id=response['thread_id'],
                usage=response['token_usage']['last'],template=checked,legal_tool=decision['tool']))
            save(out/'progress.json',records);print(json.dumps(records[-1]),flush=True)
            replay=await transport.call(root/'runtime',folder,value,ARM[1],effort='high',_mock=None if live else qwen_mock)
            assert replay==response
    assert len({r['thread_id'] for r in records})==len(records) and hashes==sources()
    save(out/'audit.json',dict(status='PASS',source_files=hashes,records=records,live=live,
        checks=['Actual SDK wire includes complete state in single user message','Pinned official Qwen template preserves every public message byte',
                'Fresh threads, no hidden-reasoning replay','Legal branch/assay decisions','Saved replay without another inference']))


def freeze(root):
    for name in ('offline-audit','live-audit'):
        audit=json.loads((root/name/'audit.json').read_text())
        assert audit['status']=='PASS' and audit['source_files']==sources()
    config=dict(version=transport.VERSION,source_files=sources(),model=ARM[1],effort='native thinking',
        expected_episodes=80,repeats=8,concurrency=4,output_token_limit=131072,context_window=262144,wall_limit_seconds=7200,manifest_sha256=digest(root/'manifest.private.json'),
        audits={name:digest(root/name/'audit.json') for name in ('offline-audit','live-audit')},
        template_sha256=digest(root/'official-chat-template.jinja'),template_source_sha256=digest(root/'template-source.json'),
        sdk_version=importlib.metadata.version('openai-codex'),codex_state=str(transport.require_isolation()),
        runtime_files={str(p.relative_to(root)):digest(p) for p in sorted((root/'runtime').rglob('*')) if p.is_file()})
    immutable(root/'configuration.json',config)
    for p,sha in config['source_files'].items():
        dest=root/'source'/Path(p).relative_to(HERE.parent);dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():shutil.copy2(p,dest)
        assert digest(dest)==sha


def report(root):
    COMPARISON.mkdir(exist_ok=True);(COMPARISON/'episodes').mkdir(exist_ok=True)
    manifest=json.loads((OLD/'manifest.private.json').read_text())
    manifest.update(version='elite8-valid-condition-comparison-qwen128-v3',qwen_condition_root=str(root),gpt_condition_root=str(OLD),
        excluded='All Qwen episodes in the original root: unsupported late system messages omitted the current state.')
    immutable(COMPARISON/'manifest.private.json',manifest)
    for arm,_,_ in base.ARMS:
        dest=COMPARISON/'episodes'/arm;source=(root if arm=='qwen-native' else OLD)/'episodes'/arm
        if not dest.is_symlink():dest.symlink_to(source,target_is_directory=True)
        assert dest.resolve()==source.resolve()
    result=base.report(COMPARISON)
    report_path=COMPARISON/'REPORT.txt';report_path.write_text(report_path.read_text().replace('65,536 output-token cap','131,072 output-token cap'))
    result['qwen_output_token_limit']=131072;save(COMPARISON/'summary.json',result)
    with (COMPARISON/'REPORT.txt').open('a') as f:
        f.write('\nQwen uses the corrected single-user-message adapter. All original Qwen attempts are excluded because current state was not delivered reliably. GPT runs are unchanged. The corrected 64k condition was also superseded by the user request for 80 fresh 128k-limit Qwen rollouts.\n')
    return result


async def run(root):
    freeze(root)
    lock=(root/'controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    rows=json.loads((root/'manifest.private.json').read_text())['environments'];queue=asyncio.Queue();hold=asyncio.Event()
    for rep in range(1,9):
        for row in rows.values():
            if not (root/'episodes'/ARM[0]/f'repeat-{rep}'/row['environment_id']/'evaluation.private.json').exists():queue.put_nowait((row,rep))
    save(root/'controller.json',dict(pid=os.getpid(),started_at_unix=time.time()))
    report(root)
    async def worker():
        while not queue.empty() and not hold.is_set():
            row,rep=queue.get_nowait();folder=root/'episodes'/ARM[0]/f'repeat-{rep}'/row['environment_id']
            try:
                result=await base.episode(root,row,ARM,rep)
                print(json.dumps(dict(repeat=rep,target=row['target'],passed=result['pass'],assays=result['metrics']['additional_assays'])),flush=True)
            except Exception as e:
                hold.set();save(folder/'infrastructure-interruption.json',dict(type=type(e).__name__,message=str(e),time=time.time()))
                print('INFRASTRUCTURE HOLD',type(e).__name__,str(e),flush=True)
            report(root)
    await asyncio.gather(*(worker() for _ in range(4)))
    base.verify(COMPARISON);print(json.dumps(report(root)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['audit','live-audit','run','report']);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();root=a.output.resolve()
    if a.action in ('audit','live-audit'):asyncio.run(audit(root,a.action=='live-audit'))
    elif a.action=='run':asyncio.run(run(root))
    else:print(json.dumps(report(root),indent=2))
