"""Two fresh repeats of the frozen eight-condition benchmark; no R1 resampling."""
from __future__ import annotations
import argparse
import concurrent.futures
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
import traceback
import urllib.parse
import urllib.request

from benchmark import digest,save
import frontier_codex as codex
import frontier_extension as ext
import frontier_replicate_stream as stream
import frontier_replicate_codex as codex_transport
from frontier_benchmark import create_episode,step_request
from frontier_protocol import BUDGET,ASSAY_COST,VERSION
from frontier_report import provider_rejection
from run import load_manifest

# Triplicate-only transport amendment. This exact client notification is not
# model output. The unchanged parser still requires one completed tool-free
# answer, a completed turn with usage, and a successful process exit.
codex.RECONNECT=re.compile(r"^(?:Reconnecting\.\.\. \d+/\d+ \((?:stream disconnected before completion: .+|request timed out|workspace routing discovery failed)\)|Reconnecting\.\.\. waiting for network \(Connection failed: error sending request\))$")
HTTPS_FALLBACK='Falling back from WebSockets to HTTPS transport. stream disconnected before completion: failed to lookup address information: nodename nor servname provided, or not known'
_parse_completed_events=codex.parse_completed_events


def parse_completed_events(events,returncode):
    # A client protocol switch is not a model/tool action. Match the observed
    # notification exactly; all other item errors remain subject to rejection.
    filtered=[e for e in events if not (e.get('type')=='item.completed'
        and e.get('item',{}).get('type')=='error'
        and e['item'].get('message')==HTTPS_FALLBACK)]
    return _parse_completed_events(filtered,returncode)


codex.parse_completed_events=parse_completed_events

HERE=Path(__file__).resolve().parent
ARMS=[*codex.ARMS,('astra-high',ext.ASTRA,'high'),('qwen-thinking',ext.QWEN,'native')]
REPLICATES=(2,3)
DEPENDENCIES=['frontier_replicate.py','frontier_replicate_stream.py','frontier_replicate_codex.py','frontier_replicate_report.py','frontier_replicate_execute.py',
    'verify_frontier_replicates.py','verify_frontier_extension_archive.py','frontier_extension.py','frontier_extension_report.py','frontier_qwen_stream.py',
    'frontier_protocol.py','frontier_benchmark.py','frontier_codex.py','frontier_report.py',
    'frontier_replay_portable.py','benchmark.py','codex_client.py','menu.py','run.py','context.py']


def dispatch(root,request,prefix):
    if request['model']==ext.QWEN:return stream.call(root,request,prefix)
    if request['model'] not in {m for _,m,_ in ARMS}:raise ValueError('Unexpected model')
    try:return codex_transport.call(root/'runtime',request,prefix)
    except ValueError:
        (prefix.parent/'error.txt').write_text(traceback.format_exc())
        if provider_rejection(prefix.parent):raise ext.ModelFailure('Provider policy rejection','provider_rejection') from None
        raise


def episode(root,row,arm,model,effort):
    # The existing transaction/replay state machine is unchanged. Dispatch is
    # widened only to the seven already-audited Codex conditions, plus free Qwen.
    return ext.episode_result(root,row,arm,model,effort)


def install_dispatch():
    ext.call=dispatch


def prepare(root,base,extension):
    root=Path(root).resolve();base=Path(base).resolve();extension=Path(extension).resolve()
    root.mkdir(exist_ok=False);(root/'preflight').mkdir();evidence=root/'replicate-1';evidence.mkdir()
    for source,label in [(base,'base'),(extension,'extension')]:
        destination=evidence/label;destination.mkdir()
        for name in ['benchmark.json','results.json','final-audit.json','per_environment.csv','archive-receipt.json']:
            if (source/name).exists():shutil.copy2(source/name,destination/name)
    for name in ['manifest.private.json','requirements-frontier.txt']:
        shutil.copy2(base/name,root/name)
    shutil.copy2(base/'snapshot-receipt.json',root/'original-input-archive.json')
    manifest=load_manifest(root/'manifest.private.json')
    if digest(root/'manifest.private.json')!=digest(extension/'manifest.private.json'):raise ValueError('Original panels differ')
    if json.loads((extension/'archive-and-relocation-verification.json').read_text())['status']!='PASS':raise ValueError('Original extension is unaudited')
    shutil.copy2(extension/'archive-and-relocation-verification.json',evidence/'extension/archive-and-relocation-verification.json')
    # Preserve the exact R1 client model metadata and instructions. Only local
    # runtime file paths change; account availability and sign-in are rechecked.
    runtime=root/'runtime';runtime.mkdir()
    cache=json.loads((Path.home()/'.codex/models_cache.json').read_text())
    requested={m for _,m,_ in ARMS if m!=ext.QWEN}
    if not requested<={m['slug'] for m in cache['models']}:raise ValueError('A requested model is no longer listed')
    catalogs={}
    for source in (base,extension):
        for model in json.loads((source/'runtime/model-catalog.json').read_text())['models']:
            if model['slug'] in catalogs and catalogs[model['slug']]!=model:raise ValueError('Original model metadata disagree')
            catalogs[model['slug']]=model
    if set(catalogs)!=requested:raise ValueError('Missing original model metadata')
    save(runtime/'model-catalog.json',{'models':list(catalogs.values())})
    for name in ['instructions.txt','executable.json']:
        if (base/'runtime'/name).read_bytes()!=(extension/'runtime'/name).read_bytes():raise ValueError('Original runtimes differ: '+name)
        shutil.copy2(base/'runtime'/name,runtime/name)
    settings=json.loads((base/'runtime/settings.json').read_text())
    other=json.loads((extension/'runtime/settings.json').read_text())
    paths={'model_catalog_json','model_instructions_file'}
    if {k:v for k,v in settings.items() if k not in paths}!={k:v for k,v in other.items() if k not in paths}:raise ValueError('Original runtime settings differ')
    settings.update(model_catalog_json=str(runtime/'model-catalog.json'),model_instructions_file=str(runtime/'instructions.txt'))
    save(runtime/'settings.json',settings)
    old_arms=codex.ARMS
    try:
        codex.ARMS=[a for a in ARMS if a[1]!=ext.QWEN];codex.audit(runtime)
    finally:codex.ARMS=old_arms
    old_identity=json.loads((base/'runtime/isolation-audit.json').read_text())['runtime']
    if codex.identity(runtime)['executable_sha256']!=old_identity['executable_sha256']:raise ValueError('Pinned Codex executable changed')
    save(runtime/'catalog-provenance.json',{'source':'Exact union of the two R1 runtime catalogs',
        'account_cache_fetched_at':cache.get('fetched_at'),'model_names':sorted(requested),'metadata_changed':False})
    # Authenticated discovery is filtered before saving; deployment credentials
    # or any other raw model configuration are never written to artifacts.
    secret=ext.key();request=urllib.request.Request('https://llmproxy.cs.washington.edu/model/info?model='+urllib.parse.quote(ext.QWEN,safe=''),headers={'Authorization':'Bearer '+secret})
    with urllib.request.urlopen(request,timeout=30) as response:raw=json.load(response)
    free=[]
    for record in raw.get('data',[]):
        if (record.get('model_name') or record.get('model'))!=ext.QWEN:continue
        info=record.get('model_info') or record.get('info') or {}
        free.append({'model':ext.QWEN,'info':{k:info.get(k) for k in ['input_cost_per_token','output_cost_per_token']}})
    if not free or any(v!=0 for row in free for v in row['info'].values()):raise ValueError('Qwen route is not verified free')
    save(root/'preflight/model-info.json',free)
    # Freeze compact R1 actions for agreement statistics, with their transaction
    # hashes and initial-prompt checks against the unchanged public state.
    with (extension/'per_environment.csv').open() as f:old={(r['arm'],r['environment']):r for r in csv.DictReader(f)}
    trajectories={a:{} for a,_,_ in ARMS};checked=0
    for name,row in manifest['environments'].items():
        obs=create_episode(row).observation()
        for arm,model,effort in ARMS:
            original=extension if arm in ('astra-high','qwen-thinking') else base
            path=original/'runs'/arm/name;request_path=path/'step-000.request.json'
            if json.loads(request_path.read_text())!=step_request(obs,model,effort):raise ValueError('R1 initial request differs')
            files=sorted(path.glob('*.transition.json'));actions=[json.loads(p.read_text())['action']['action'] for p in files]
            if len(actions)!=int(float(old[arm,name]['queries_used']))+int(float(old[arm,name]['stopped'])):raise ValueError('R1 action count mismatch')
            trajectories[arm][name]={'actions':actions,'initial_request_sha256':digest(request_path),
                                    'transition_sha256':[digest(p) for p in files]};checked+=1
    save(evidence/'actions.json',trajectories)
    for replicate in REPLICATES:
        destination=root/f'replicate-{replicate}';destination.mkdir();shutil.copytree(runtime,destination/'runtime')
    shutil.copy2(base/'preflight/environments.csv',root/'preflight/environments.csv')
    save(root/'preflight/design-audit.json',{'status':'PASS','original_initial_prompts_checked':checked,
        'original_environments':100,'new_replicates':[2,3],'new_episodes':1600,'inference_calls':0,
        'environment_seeds_starts_and_id_keys':'unchanged','original_outputs_copied_into_new_runs':0})
    print(json.dumps({'prepared':str(root),'new_episodes':1600,'original_prompts_checked':checked}),flush=True)


def freeze(root):
    root=Path(root).resolve();sources=root/'source';sources.mkdir(exist_ok=False)
    for name in DEPENDENCIES:shutil.copy2(HERE/name,sources/name)
    shutil.copytree(HERE/'tests',sources/'tests',ignore=shutil.ignore_patterns('__pycache__'))
    evidence={str(p.relative_to(root)):digest(p) for p in (root/'replicate-1').rglob('*') if p.is_file()}
    save(root/'benchmark.json',dict(version='frontier100-triplicate-v1',replicates=[1,2,3],new_replicates=[2,3],
        original_episodes=800,new_episodes=1600,total_episodes=2400,environments=100,
        arms=[dict(arm=a,model=m,effort=e) for a,m,e in ARMS],protocol=VERSION,budget=BUDGET,assay_cost=ASSAY_COST,
        manifest_sha256=digest(root/'manifest.private.json'),runtime=codex.identity(root/'runtime'),
        qwen={'model':ext.QWEN,'temperature':.6,'max_tokens':16384,'thinking':'native','streaming':True,
              'input_cost_per_token':0,'output_cost_per_token':0,'pricing_evidence_sha256':digest(root/'preflight/model-info.json')},
        memory='Fresh complete public state only. No previous reasoning or rationales replayed.',
        sampling='Two fresh unseeded model samples per fixed model/environment cell. Same environment seed, start, IDs and menu algorithm. New response directories; original answers never reused as repeats.',
        failures='Explicit provider rejection or completed invalid/truncated output retains earned reward with no extra assay or fake STOP. Infrastructure failures pause the affected replicate/condition.',
        analysis='Three repeats per environment; average repeats before 100-group paired bootstrap. Report within-environment SD, replicate means, action agreement and 28 simultaneous model contrasts; never treat 300 episodes per model as independent environments.',
        evidence_sha256=evidence,code_sha256={name:digest(HERE/name) for name in DEPENDENCIES}))


def check(root,online=True):
    cfg=json.loads((root/'benchmark.json').read_text())
    if digest(root/'manifest.private.json')!=cfg['manifest_sha256']:raise ValueError('Panel changed')
    for name,sha in cfg['code_sha256'].items():
        if digest(HERE/name)!=sha:raise ValueError('Frozen code changed: '+name)
    for name,sha in cfg['evidence_sha256'].items():
        if digest(root/name)!=sha:raise ValueError('Original evidence changed: '+name)
    for name,sha in cfg.get('transport_amendment_files_sha256',{}).items():
        if digest(root/name)!=sha:raise ValueError('Transport amendment changed: '+name)
    if digest(root/'preflight/model-info.json')!=cfg['qwen']['pricing_evidence_sha256']:raise ValueError('Price evidence changed')
    if online:
        if codex.identity(root/'runtime')!=cfg['runtime']:raise ValueError('Runtime changed')
        audit=json.loads((root/'runtime/isolation-audit.json').read_text())
        expected=[dict(arm=a,model=m,effort=e) for a,m,e in ARMS if m!=ext.QWEN]
        actual=[{k:v[k] for k in ['arm','model','effort']} for v in audit['arms']]
        if audit['runtime']!=cfg['runtime'] or actual!=expected or any(v['offered_tool_count'] for v in audit['arms']):raise ValueError('Runtime serialization audit changed')
        for rep in REPLICATES:
            if codex.identity(root/f'replicate-{rep}'/'runtime')!=cfg['runtime']:raise ValueError('Replicate runtime changed')
        login=subprocess.run([codex.executable(root/'runtime'),'login','status'],capture_output=True,text=True,env=codex.clean_env())
        if login.returncode or 'Logged in using ChatGPT' not in login.stdout+login.stderr:raise ValueError('Codex ChatGPT authentication required')
    return cfg


def run(root,codex_workers=24,qwen_workers=16):
    root=Path(root).resolve()
    with (root/'runner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);check(root);install_dispatch()
        manifest=load_manifest(root/'manifest.private.json')
        jobs=[(rep,row,a,m,e) for rep in REPLICATES for row in manifest['environments'].values() for a,m,e in ARMS]
        jobs.sort(key=lambda j:hashlib.sha256(f'triplicate:20261109:{j[0]}:{j[1]["environment_id"]}:{j[2]}'.encode()).hexdigest())
        started=time.time();counts={str(rep):{a:dict(complete=0,model_failure=0,paused=0,infrastructure_error=0) for a,_,_ in ARMS} for rep in REPLICATES};errors=[]
        save(root/'runner.json',dict(pid=os.getpid(),codex_workers=codex_workers,qwen_workers=qwen_workers,started_at_unix=started))
        with concurrent.futures.ThreadPoolExecutor(max_workers=codex_workers) as cp,concurrent.futures.ThreadPoolExecutor(max_workers=qwen_workers) as qp:
            futures={(qp if m==ext.QWEN else cp).submit(episode,root/f'replicate-{rep}',row,a,m,e):(rep,a,row['environment_id']) for rep,row,a,m,e in jobs}
            for future in concurrent.futures.as_completed(futures):
                rep,arm,name=futures[future]
                try:result=future.result();counts[str(rep)][arm][result['status']]+=1
                except Exception as exc:
                    counts[str(rep)][arm]['infrastructure_error']+=1;errors.append(dict(replicate=rep,arm=arm,environment=name,error=str(exc)))
                    (root/f'replicate-{rep}'/('PAUSE-'+arm)).write_text('Paused after infrastructure error; inspect before resuming.\n')
                    (root/f'replicate-{rep}'/'runs'/arm/name/'error.txt').write_text(traceback.format_exc())
                value=dict(expected=1600,by_replicate=counts,accounted=sum(c['complete']+c['model_failure'] for arms in counts.values() for c in arms.values()),
                           errors=errors,started_at_unix=started,updated_at_unix=time.time())
                save(root/'progress.json',value);print(json.dumps(value),flush=True)
        value['status']='complete' if value['accounted']==1600 and not errors else 'incomplete';save(root/'completion.json',value)
        if value['status']!='complete':raise RuntimeError('Triplicate run incomplete; inspect retained evidence')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['prepare','freeze','run']);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--base',type=Path);p.add_argument('--extension',type=Path);p.add_argument('--codex-workers',type=int,default=24);p.add_argument('--qwen-workers',type=int,default=16)
    a=p.parse_args()
    if a.command=='prepare':prepare(a.root,a.base,a.extension)
    elif a.command=='freeze':freeze(a.root)
    else:run(a.root,a.codex_workers,a.qwen_workers)
