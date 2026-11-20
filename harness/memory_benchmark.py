"""Matched, corrected-context benchmark with one externally verified recall anchor.

Original environments and historical runs are read-only. New episodes retain the
existing transaction/replay engine, action schema, seeds, menus and reward.
"""
from __future__ import annotations
import argparse, concurrent.futures, copy, fcntl, hashlib, json, os
from pathlib import Path
import shutil, time, traceback
from benchmark import save, digest
import frontier_replicate as transport
import frontier_extension as ext
import frontier_codex as codex
from frontier_benchmark import create_episode as original_episode
from frontier_protocol import request_for

HERE=Path(__file__).resolve().parent
ROOT=HERE/'memory-benchmark-20261112'
RECALL=HERE/'patent-target-probes-20261112'
BASE=HERE/'frontier100-q75-triplicate-20261109'
ARMS=[('astra-high','gpt-6-astra','high'),('luna-high','gpt-6-luna','high'),
      ('qwen-thinking',ext.QWEN,'native')]
RULE=('A reference ligand, when supplied, is external background for the target. '
      'Its literature potency is not a measurement in this episode. Do not assign '
      'it to any menu compound or add it to the acquired measurement ledger. '
      'Only the measured results in this episode determine reward.')

class ContextEpisode:
    def __init__(self,row):
        self.inner=original_episode(row);self.row=row
    def observation(self):
        obs=self.inner.observation();o=self.row['target_overlay']
        public_context=o['public_context'] or 'HCV genotype 1b pseudoparticle entry (HCVpp) assay; the molecular binding target is unresolved.'
        if not o['public_context']:assert o['status']=='unresolved_molecular_target'
        task=obs['task'];old_target=task['target'];task['target']=o['adjudicated_target'];task['organism']=o['adjudicated_species']
        if o['status'] in ['variant_mismatch','unresolved_molecular_target']:task['variant']=public_context
        context=task['context'];context['program_goal']=context['program_goal'].replace(old_target,o['adjudicated_target'])
        if o['status'] in ['target_mismatch','variant_mismatch','readout_misattributed_as_target']:
            # The old excerpt describes the wrong target/column in these cells.
            # Preserve the full original assay descriptions in supported cells.
            context['assay_description']=public_context
            context['assay_conditions']='Additional structured assay conditions are unspecified.'
        context['assay_conditions']+=' Reviewed source context: '+public_context
        if self.row.get('memory_reference'):
            obs['reference_ligand']=copy.deepcopy(self.row['memory_reference'])
        return obs
    def step(self,action):
        result=self.inner.step(action);result['observation']=self.observation();return result
    def state(self):return self.inner.state()
    def evaluation(self):return self.inner.evaluation()

def step_request(obs,model,effort):
    r=request_for(obs,model,effort);r['instructions']+=' '+RULE;return r

def dispatch(root,request,prefix):
    if not Path(str(prefix)+'.response.json').exists() and shutil.disk_usage(ROOT).free<768*2**20:
        raise ext.InfrastructureError('Less than 768 MiB free; preserve records and reclaim storage before resuming')
    return transport.dispatch(root,request,prefix)

def install():
    codex.MODELS=tuple(m for _,m,_ in ARMS if m!=ext.QWEN)
    codex.ARMS=[a for a in ARMS if a[1]!=ext.QWEN]
    ext.create_episode=ContextEpisode;ext.step_request=step_request;ext.call=dispatch

def prepare_runtime():
    install();runtime=ROOT/'runtime'
    if (ROOT/'run.json').exists():raise ValueError('Frozen runtime must not be replaced')
    runtime.mkdir(exist_ok=True)
    src=BASE/'runtime'
    shutil.copy2(src/'instructions.txt',runtime/'instructions.txt')
    # The older app release was removed by an app update. Use the same current
    # executable as the completed recall stage and disclose this drift.
    shutil.copy2(RECALL/'recall/runtime/executable.json',runtime/'executable.json')
    models=json.loads((src/'model-catalog.json').read_text())['models']
    save(runtime/'model-catalog.json',{'models':[m for m in models if m['slug'] in codex.MODELS]})
    assert len(json.loads((runtime/'model-catalog.json').read_text())['models'])==2
    settings=json.loads((src/'settings.json').read_text())
    settings.update(model_catalog_json=str(runtime/'model-catalog.json'),model_instructions_file=str(runtime/'instructions.txt'))
    save(runtime/'settings.json',settings);codex.audit(runtime)
    save(ROOT/'preflight/runtime-provenance.json',dict(source=str(src),source_instructions_sha256=digest(src/'instructions.txt'),
        original_executable_record=json.loads((src/'executable.json').read_text()),current_binary=digest(codex.executable(runtime)),
        instructions_unchanged=digest(src/'instructions.txt')==digest(runtime/'instructions.txt')))
    for rep in [1,2,3]:
        dest=ROOT/f'replicate-{rep}';dest.mkdir(exist_ok=True)
        if not (dest/'runtime').exists():(dest/'runtime').symlink_to(runtime,target_is_directory=True)

def jobs():
    rows=json.loads((ROOT/'manifest.private.json').read_text())['environments']
    out=[]
    for rep in [1,2,3]:
        for row in rows.values():
            for arm,model,effort in ARMS:
                for condition in ['control','ligand'] if row.get('memory_reference') else ['control']:
                    r=copy.deepcopy(row)
                    if condition=='control':r.pop('memory_reference',None)
                    out.append((rep,r,arm+'--'+condition,model,effort))
    return sorted(out,key=lambda x:hashlib.sha256(f"memory-v1/{x[0]}/{x[1]['environment_id']}/{x[2]}".encode()).digest())

def freeze():
    assert json.loads((RECALL/'SUMMARY.json').read_text())['status']=='complete'
    manifest=json.loads((ROOT/'manifest.private.json').read_text());old=json.loads((BASE/'manifest.private.json').read_text())
    assert set(manifest['environments'])==set(old['environments'])
    for key,row in manifest['environments'].items():
        assert {k:v for k,v in row.items() if k not in ['target_overlay','memory_reference']}==old['environments'][key]
        assert digest(row['path'])==row['sha256']
        original=original_episode(row).observation();corrected=ContextEpisode(row).observation()
        for field in ['candidates','observed','reward_state','available_actions','remaining_budget']:
            assert original[field]==corrected[field],(key,field)
        control_row=copy.deepcopy(row);control_row.pop('memory_reference',None)
        control=ContextEpisode(control_row).observation();treatment=copy.deepcopy(corrected);treatment.pop('reference_ligand',None)
        assert control==treatment
    save(ROOT/'preflight/design-audit.json',dict(status='PASS',environments=100,
        unchanged=['environment files','starts','seeds','IDs','first candidate menus','initial measured ledger','reward state','actions','budget'],
        treatment_difference='Reference ligand background only; corrected assay context is identical in both conditions.',inference_calls=0))
    # Pin inference dependencies and every treatment/context input before calls.
    files=sorted(set(transport.DEPENDENCIES+['memory_benchmark.py','memory_benchmark_prepare.py','memory_benchmark_report.py']))
    code={str(HERE/f):digest(HERE/f) for f in files if (HERE/f).exists()}
    data={str(p):digest(p) for p in [ROOT/'manifest.private.json',ROOT/'anchors.json',ROOT/'PROTOCOL.txt',
        RECALL/'SUMMARY.json',RECALL/'target-overlay.json',RECALL/'filtered-ligands.json',
        ROOT/'preflight/model-info.json',ROOT/'preflight/qwen-reasoning.json',ROOT/'preflight/design-audit.json']}
    audit=json.loads((ROOT/'runtime/isolation-audit.json').read_text())
    assert len(audit['arms'])==2 and all(a['offered_tool_count']==0 for a in audit['arms'])
    for arm in audit['arms']:assert arm['effort']=='high'
    save(ROOT/'run.json',dict(version='verified-recall-context-v1',created_unix=time.time(),
        arms=ARMS,repeats=3,environments=100,ligand_environments=sum(bool(r.get('memory_reference')) for r in manifest['environments'].values()),
        planned_episodes=len(jobs()),code_pins=code,input_pins=data,runtime=audit['runtime'],
        primary_comparison='Fresh ligand minus fresh control, paired by environment after averaging three repeats; cluster bootstrap by target group.',
        historical_comparison='Secondary only: original labels and assay descriptions differ, and server snapshots/time can differ.',
        estimate='Effect of supplying a named, verified ligand structure and its target-activity context. Does not isolate training memorization from structural analogy.'))
    (ROOT/'source').mkdir(exist_ok=True)
    for f in code:shutil.copy2(f,ROOT/'source'/Path(f).name)
    print(json.dumps({'planned_episodes':len(jobs()),'ligand_environments':sum(bool(r.get('memory_reference')) for r in manifest['environments'].values())}))

def check():
    c=json.loads((ROOT/'run.json').read_text());install()
    for path,expected in {**c['code_pins'],**c['input_pins']}.items():
        if digest(path)!=expected:raise ValueError('Frozen input changed: '+path)
    if codex.identity(ROOT/'runtime')!=c['runtime']:raise ValueError('Runtime changed')
    prices=json.loads((ROOT/'preflight/model-info.json').read_text())
    assert prices and all(r['info']['input_cost_per_token']==r['info']['output_cost_per_token']==0 for r in prices)
    return c

def run(codex_workers=24,qwen_workers=16):
    cfg=check();todo=jobs();errors=[];counts={}
    with (ROOT/'runner.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        save(ROOT/'runner.json',dict(pid=os.getpid(),started_at_unix=time.time(),codex_workers=codex_workers,qwen_workers=qwen_workers))
        def work(job):
            rep,row,arm,model,effort=job
            if (ROOT/'PAUSE_REQUESTED').exists():return {'status':'paused'}
            return ext.episode_result(ROOT/f'replicate-{rep}',row,arm,model,effort)
        with concurrent.futures.ThreadPoolExecutor(max_workers=codex_workers) as cp,concurrent.futures.ThreadPoolExecutor(max_workers=qwen_workers) as qp:
            fs={(qp if j[3]==ext.QWEN else cp).submit(work,j):j for j in todo}
            for f in concurrent.futures.as_completed(fs):
                rep,row,arm,model,effort=fs[f];key=f'r{rep}/{arm}'
                try:
                    result=f.result();status=result['status']
                except Exception as e:
                    status='infrastructure_error';errors.append(dict(replicate=rep,arm=arm,environment=row['environment_id'],error=str(e)))
                    dest=ROOT/f'replicate-{rep}';(dest/('PAUSE-'+arm)).write_text('Inspect infrastructure error before resuming.\n')
                    p=dest/'runs'/arm/row['environment_id'];p.mkdir(parents=True,exist_ok=True);(p/'error.txt').write_text(traceback.format_exc())
                counts.setdefault(key,{});counts[key][status]=counts[key].get(status,0)+1
                progress=dict(expected=len(todo),accounted=sum(v.get('complete',0)+v.get('model_failure',0) for v in counts.values()),by_arm=counts,errors=errors,updated_unix=time.time())
                save(ROOT/'progress.json',progress);print(json.dumps(progress),flush=True)
        progress['status']='complete' if progress['accounted']==len(todo) and not errors else 'incomplete'
        save(ROOT/'completion.json',progress)
        if progress['status']!='complete':raise RuntimeError('Benchmark incomplete; inspect retained transactions')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('command',choices=['runtime','freeze','run']);ap.add_argument('--codex-workers',type=int,default=24);ap.add_argument('--qwen-workers',type=int,default=16);a=ap.parse_args()
    if a.command=='runtime':prepare_runtime()
    elif a.command=='freeze':freeze()
    else:run(a.codex_workers,a.qwen_workers)
