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
from tail_cost import verify_tokenizer
import importlib.util
FOLDER=W/'rl_update300_full_context_20261224'
spec=importlib.util.spec_from_file_location('frozen_full',FOLDER/'evaluate.py')
full=importlib.util.module_from_spec(spec)
spec.loader.exec_module(full)
CAPPED=W/'rl_effort_match_20261225'
REF=FOLDER/'results/evaluation/update-300-full-context'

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
    assert (CAPPED/'STOP').exists()
    assert subprocess.check_output(['systemctl','--user','show','medchem-effort-match.service','-p','ActiveState','--value'],text=True).strip()=='inactive'
    for f in [OLD/'run.lock',PILOT/'results/run.lock']:
        with f.open('r') as fd:
            fcntl.flock(fd,fcntl.LOCK_EX | fcntl.LOCK_NB)

def backend(effort):
    cfg=dict(read(SRC/'panel-plan.json')['config'],effort=effort)
    return full.EvaluationBackend(cfg,parent.engine.Meter(cfg))

def check_wire(b,obs,ref=None):
    messages,prompt,_=provider.render(b.renderer,obs,dict(b.config))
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
    paused()
    full.OUT=OUT/'renderer-check'
    b,cases,panel,selection,state,_=full.prepare()
    assert state==CK
    assert read(full.OUT/'plan.json')==read(FOLDER/'results/plan.json')
    orig.OUT=OUT
    parent.engine.ROOT=ROOT
    parent.engine.OUT=OUT
    verify_tokenizer(b.renderer.tokenizer)
    frozen=read(CAPPED/'plan.json')
    assert frozen['policies']==POLICIES and selection['heldout_targets']==frozen['heldout']
    prior=read(REF/'summary.json')
    assert prior['policy']==CK
    episodes=[]
    for label in frozen['heldout']:
        es=prior['targets'][label]['episodes']
        assert [e['seed'] for e in es]==frozen['seeds'][label]
        episodes.extend(es)
    assert len(episodes)==64 and sum(e['termination']=='output_limit' for e in episodes)==2
    high=statistics.mean(e['output_tokens'] for e in episodes)
    assert high==137171.203125
    # Project an uninterrupted rollout at the full assay horizon. Output length
    # interpolation uses training histories only, never a held-out reward.
    counts=[read(CAPPED/'results/calibration/base/0.70'/f'{i:02d}'/'count.json') for i in range(32)]
    lo=statistics.mean(a['reference_length'] for a in counts)
    hi=statistics.mean(a['generated'] for a in counts)
    target=high/statistics.mean(frozen['assays'].values())
    e=round(.05+(.70-.05)*math.log(target/lo)/math.log(hi/lo),2)
    assert e==.58
    v=backend(e)
    for label in frozen['heldout']:
        ep=parent.Episode(*cases[label])
        obs=orig.observe(ep,[],v.config['contract'])
        ref=read(FOLDER/'results/initial-prompts'/f'{label}.json')
        _,prompt=check_wire(v,obs,ref)
        assert obs['response_token_limit']+len(prompt.to_ints())==65536
    plan=dict(frozen,code={f.name:digest(f) for f in (ROOT/'setup_eval.py',ROOT/'evaluate.py')},
        full_plan=digest(FOLDER/'results/plan.json'),full_summary=digest(REF/'summary.json'),
        reference={'ppo':'update-300-full-context'},reference_tokens={'ppo':high},
        config=dict(frozen['config'],effort=e,max_new_tokens='65536 minus actual prompt'),
        aim='One full-context vanilla run versus full-context PPO 300. No partial capped results.',
        calibration=dict(archived_vanilla_mean=lo,vanilla_070_mean=hi,target_per_decision=target,
        method='Log linear interpolation of output per decision. Project full horizon without early terminations.',
        selected=e,source=digest(CAPPED/'results/calibrated.json')))
    pin(ROOT/'plan.json',plan)
    return plan,cases


def measure(record,check=None):
    tokens=record['output_ids']
    allowance=65536-len(record['input_ids'])
    assert record['sampling_params']['max_tokens']==allowance==record['observation']['response_token_limit']
    assert 0<len(tokens)<=allowance
    assert record['stop_reason'] in ('length','stop')
    cutoff=record['stop_reason']=='length'
    assert record['ended_with_eos']!=cutoff and (not cutoff or len(tokens)==allowance)
    think=visible=0
    mode=None
    for i,t in enumerate(tokens):
        if i and tokens[i-1]==200001 and t in (200008,200004):mode=t
        elif t in (200010,200006,200001):mode=None
        elif mode==200008:think+=1
        elif mode==200004:visible+=1
    return dict(reasoning=think,visible=visible,generated=len(tokens),cutoff=cutoff,
                committed=record['assay_committed'],invalid=not record['assay_committed'] and not cutoff)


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
        assert name=='base'
        sampler=await asyncio.wait_for(service.create_sampling_client(base_model=FREE),3600)
        yield sampler
        ok=True
    finally:
        await asyncio.wait_for(service.close('success' if ok else 'errored'),60)
