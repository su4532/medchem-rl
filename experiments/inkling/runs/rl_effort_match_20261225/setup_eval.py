"""Re-use the fixed 20 percent acquisition panel and change only Inkling effort."""
from pathlib import Path
import asyncio,sys,os,math,time,subprocess,fcntl,json,statistics
from contextlib import asynccontextmanager
import tinker
assert __debug__
ROOT=Path(__file__).resolve().parent
W=ROOT.parent
SRC=W/'rl_multitarget20_ppo400_20261223'
OLD=SRC/'results'
OUT=ROOT/'results'
PILOT=W/'rl_length_pilot_20261225'
sys.path.insert(0,str(SRC))
sys.path.insert(0,str(PILOT))
import multienv_train as orig
from multienv_train import read,save,digest,provider,parent
from tail_cost import measure,verify_tokenizer
FREE='thinkingmachines/Inkling-2-Mini:peft:65536:free'
CK='tinker://PRIVATE/weights/multitarget20-update-300'
POLICIES={'base':FREE,'ppo':CK}
REFERENCE={'base':'base','ppo':'update-300'}
UNITS=['medchem-multitarget20-ppo400.service','medchem-length-pilot.service']

def pin(f,v):
    if f.exists():
        if read(f)!=v:raise ValueError('Mismatch at '+str(f))
    else:save(f,v)

def status(phase,**d):
    row=dict(phase=phase,time=time.time(),**d)
    save(OUT/'progress.json',row)
    print(json.dumps(row),flush=True)

def paused():
    assert (ROOT/'paused.json').exists()
    state=read(ROOT/'paused.json')
    assert state==read(OLD/'resume.json') and state['updates']>=350
    assert state['milestones']['300']==CK and state['checkpoint']!=CK
    for unit in UNITS:
        assert subprocess.check_output(['systemctl','--user','show',unit,'-p','ActiveState','--value'],text=True).strip()=='inactive'
    for f in [OLD/'run.lock',PILOT/'results/run.lock']:
        with f.open('r') as fd:
            fcntl.flock(fd,fcntl.LOCK_EX | fcntl.LOCK_NB)

def backend(effort):
    cfg=dict(read(SRC/'panel-plan.json')['config'],effort=effort)
    return provider.Backend(cfg,parent.engine.Meter(cfg))

def check_wire(b,obs,ref=None):
    messages,prompt,_=provider.render(b.renderer,obs,b.config)
    ids=prompt.to_ints()
    prefix=b.renderer.tokenizer.decode(ids)
    expected=str(b.config['effort']) if b.config['effort'] else '0'
    assert 'Thinking effort level: '+expected+'<|end_message|>' in prefix, 'effort marker mismatch'
    if ref is not None:
        assert messages==ref['messages']
        old=ref['input_ids'] if 'input_ids' in ref else ref['token_ids']
        assert b.renderer.tokenizer.decode(ids)==b.renderer.tokenizer.decode(old).replace(
          'Thinking effort level: 0.05<|end_message|>', 'Thinking effort level: '+expected+'<|end_message|>',1)
    return messages,prompt

def setup():
    orig.OUT=OUT/'renderer-check'
    b,cases,panel=orig.prepare()
    assert read(orig.OUT/'runtime-plan.json')==read(OLD/'runtime-plan.json')
    orig.OUT=OUT
    parent.engine.ROOT=ROOT
    parent.engine.OUT=OUT
    cfg=panel['config']
    assert cfg['model']==FREE and cfg['rank']==8 and cfg['effort']==.05
    assert cfg['max_new_tokens']==16384 and cfg['temperature']==1. and cfg['top_p']==1. and cfg['top_k']==-1
    assert panel['assay_budget_percent']==20
    verify_tokenizer(b.renderer.tokenizer)
    sel=read(OLD/'selection.json')
    train=sel['training_targets']
    hold=sel['heldout_targets']
    assert hold==panel['heldout'] and not set(train)&set(hold) and len(hold)==len(train)==8
    assert read(OLD/'resume.json')['milestones']['300']==CK
    seeds={}; ref={}; hours={}
    for name,stage in REFERENCE.items():
        r=read(OLD/'evaluation'/stage/'summary.json')
        assert r['policy']==POLICIES[name]
        vals=[]
        for label in hold:
            episodes=r['targets'][label]['episodes']
            assert len(episodes)==8
            these=[e['seed'] for e in episodes]
            assert these==seeds.setdefault(label,these)
            vals.extend(e['output_tokens'] for e in episodes)
        ref[name]=statistics.mean(vals)
    assert ref=={'base':1652223/64,'ppo':6454736/64}
    for e in (.05,.01,.9,0.):
        sample=backend(e)
        for label in train+hold:
            ep=parent.Episode(*cases[label])
            obs=orig.observe(ep,[],cfg['contract'])
            check_wire(sample,obs,read(OLD/'initial-prompts'/f'{label}.json'))
    plan=dict(policies=POLICIES,reference=REFERENCE,reference_tokens=ref,heldout=hold,train=train,seeds=seeds,
        assay_budget_percent=20,assays={k:panel['cases'][k]['new_assays'] for k in hold},
        config=cfg,runtime=read(OLD/'runtime-plan.json'),
        selection_hash=digest(OLD/'selection.json'),sequence_notes={k:panel['cases'][k]['protein_sequence_status'] for k in train+hold},
        code={p.name:digest(p) for p in [ROOT/'setup_eval.py',ROOT/'calibrate.py',PILOT/'tail_cost.py']},
        aim='Match average generated tokens per scheduled rollout, including cutoff turns. Report actual gaps, reasoning and input tokens separately. No scores for calibration.',
        candidate_limit=2,calibration_prompts_per_candidate=32,match_tolerance=.15)
    pin(ROOT/'plan.json',plan)
    return plan,cases

@asynccontextmanager
async def client(name):
    paused()
    if (ROOT/'STOP').exists():raise RuntimeError('Stopped')
    rest=tinker.RestClient()
    caps=await rest.get_server_capabilities()
    assert any(m.model_name==FREE and m.sampleable and m.max_context_length==65536 for m in caps.supported_models)
    info=await rest.get_weights_info_by_tinker_path(CK)
    assert info.base_model==FREE and info.is_lora and info.lora_rank==8
    held=read(ROOT/'paused.json')['checkpoint']
    saved=await rest.get_weights_info_by_tinker_path(held)
    assert saved.base_model==FREE and saved.is_lora
    usage=(await tinker.AdminClient().get_current_checkpoint_storage_usage()).model_dump(mode='json')
    assert usage['effective_rate_usd_per_gigabyte_month']==0 and sum(x['checkpoint_count'] for x in usage['data'])<100
    service=tinker.ServiceClient(display_name='20pct output match '+name)
    ok=False
    try:
        status('loading',policy=name)
        if name=='base':
            sampler=await asyncio.wait_for(service.create_sampling_client(base_model=FREE),3600)
        else:
            assert name=='ppo'
            loaded=await asyncio.wait_for(service.create_training_client_from_state(CK),3600)
            meta=loaded.get_info().model_dump(mode='json')
            assert meta['model_data']['model_name']==FREE and meta['lora_rank']==8
            save(OUT/'loads'/f'{time.time_ns()}.json',dict(checkpoint=CK,meta=meta))
            sampler=await asyncio.wait_for(loaded.save_weights_and_get_sampling_client(),3600)
        yield sampler
        ok=True
    finally:
        await asyncio.wait_for(service.close('success' if ok else 'errored'),60)
