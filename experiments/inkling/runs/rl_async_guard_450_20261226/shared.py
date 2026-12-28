"""Shared, frozen inputs for the sampler sweep and the async continuation."""
import asyncio, fcntl, hashlib, json, logging, os, sys, time
from collections import Counter
from pathlib import Path
assert __debug__
os.umask(0o077)
ROOT=Path(__file__).resolve().parent
PREV=ROOT.parent/'rl_length_from400_20261226'
sys.path.insert(0,str(PREV))
import continue_training as t
from continue_training import orig,parent,tinker,provider,save,read,digest
from environment import InvalidAction
def pin(p,value):
    if p.exists():assert read(p)==value, str(p)
    else:save(p,value)
def locked():
    f=(ROOT/'orchestration.lock').open('a')
    fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not (ROOT/'STOP').exists() and (t.PILOT/'STOP').exists()
    return f
def event(root,phase,**kw):
    item=dict(phase=phase,at=time.time(),**kw)
    save(root/'progress.json',item)
    print(json.dumps(item,allow_nan=False),flush=True)
class Status(logging.Handler):
    """Keep SDK warning categories and HTTP status counts only."""
    def __init__(self):
        super().__init__();self.counts=Counter()
        h=logging.getLogger('httpx');h.setLevel(logging.INFO);h.propagate=False;h.addHandler(self)
        h=logging.getLogger('tinker');h.addHandler(self)
    def emit(self,record):
        if record.name=='httpx':
            import re
            m=re.search(r'HTTP/\d[.\d]* (\d{3})',record.getMessage())
            if m:self.counts['http_'+m[1]]+=1
        elif record.levelno>=logging.WARNING:
            s=record.getMessage().lower()
            for name in ['429','concurrent','rate limit','capacity','paused','retry','timeout']:
                if name in s:self.counts[name]+=1;break
            else:self.counts['other_warning']+=1
def setup(out,display):
    saved=PREV/'results'
    assert digest(saved/'report.json')=='2b5f58e3de66c79c137f3ebd1e70b69d57955667ed5da2049d2d5a1d032c298d'
    state=read(saved/'resume.json')
    assert state['updates']==450 and state['groups']==461 and state['checkpoint']==read(saved/'report.json')['checkpoint']
    plan=read(PREV/'plan.json')
    assert digest(PREV/'continue_training.py')==plan['source_sha256']
    assert digest(t.cost.__file__)==plan['cost_sha256'] and digest(orig.__file__)==plan['original_runtime']['runner_sha256']
    assert digest(t.SRC/'panel-plan.json')==plan['panel_sha256']
    assert digest(saved/'selection.json')==plan['selection_sha256']
    orig.OUT=out
    b,cases,panel=orig.prepare()
    parent.engine.ROOT=ROOT
    parent.engine.OUT=out
    assert b.meter.path.parent==out and b.owned_path.parent==out
    assert read(out/'runtime-plan.json')==plan['original_runtime']
    assert all(v==plan['original_config'][k] for k,v in b.config.items() if k not in ['target_updates','eval_checkpoints','display_name'])
    assert b.config['model']=='thinkingmachines/Inkling-2-Mini:peft:65536:free' and b.config['effort']==.05
    assert b.config['group_size']==8 and b.config['max_new_tokens']==16384 and b.config['loss_divisor']==16384
    t.cost.verify_tokenizer(b.renderer.tokenizer)
    b.config['display_name']=display
    train=read(saved/'selection.json')['training_targets']
    assert len(set(train))==8 and not set(train)&set(read(saved/'selection.json')['heldout_targets'])
    pin(out/'origin.json',state)
    return b,{k:cases[k] for k in train},state
async def connect(b,state,out):
    info=await b.connect(state['checkpoint'])
    assert info['model_info']['model_data']['model_name']==orig.BASE
    save(out/'provider-info.json',info)
    return b.training.model_id
