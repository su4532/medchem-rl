"""Compare complete step100/step200 exports, with bounded-memory CPU arithmetic."""
import hashlib, json, math
from collections import defaultdict
from pathlib import Path
import torch
from safetensors import safe_open

OUT=Path(__file__).resolve().parent
torch.set_num_threads(2)
files={v:next((OUT/f'weights{v}').rglob('adapter_model.safetensors')) for v in (100,200)}
configs={v:json.loads(p.with_name('adapter_config.json').read_text()) for v,p in files.items()}
assert configs[100]==configs[200]
stats=defaultdict(lambda:dict(tensors=0,changed_tensors=0,elements=0,changed_elements=0,delta_ss=0.,before_ss=0.,after_ss=0.,max_abs_delta=0.))
rows=[]
with safe_open(files[100],framework='pt',device='cpu') as before, safe_open(files[200],framework='pt',device='cpu') as after:
    keys=list(before.keys());assert set(keys)==set(after.keys())
    for i,key in enumerate(keys):
        a,b=before.get_tensor(key),after.get_tensor(key)
        assert a.shape==b.shape and a.dtype==b.dtype
        d2=a2=b2=mx=0.;changed=0
        av,bv=a.reshape(-1),b.reshape(-1)
        for start in range(0,a.numel(),1000000):
            x,y=av[start:start+1000000].double(),bv[start:start+1000000].double()
            assert torch.isfinite(x).all() and torch.isfinite(y).all()
            d=y-x;changed+=int(torch.count_nonzero(d));d2+=float(d@d);a2+=float(x@x);b2+=float(y@y);mx=max(mx,float(d.abs().max()))
        family='lora_A' if '.lora_A.' in key else 'lora_B' if '.lora_B.' in key else 'other'
        rows.append(dict(name=key,shape=list(a.shape),dtype=str(a.dtype),elements=a.numel(),changed_elements=changed,delta_l2=math.sqrt(d2),max_abs_delta=mx))
        for cat in ('all',family):
            s=stats[cat];s['tensors']+=1;s['changed_tensors']+=int(changed>0);s['elements']+=a.numel();s['changed_elements']+=changed
            s['delta_ss']+=d2;s['before_ss']+=a2;s['after_ss']+=b2;s['max_abs_delta']=max(s['max_abs_delta'],mx)
        if i%64==0:print(f'Compared {i+1}/{len(keys)}',flush=True)
    key=next(k for k in keys if '.attn.' in k and '.lora_A.' in k and before.get_tensor(k).ndim==2)
    bkey=key.replace('.lora_A.','.lora_B.')
    ai,af=before.get_tensor(key).double(),after.get_tensor(key).double()
    bi,bf=before.get_tensor(bkey).double(),after.get_tensor(bkey).double()
    left=torch.cat([bf,bi],1);right=torch.cat([af,-ai],0)
    norm2=float(((left.T@left)*(right@right.T)).sum())
    scale=configs[200]['lora_alpha']/configs[200]['r']
    effective=dict(a_tensor=key,b_tensor=bkey,scale=scale,scaled_BA_difference_frobenius=scale*math.sqrt(max(0,norm2)))
for s in stats.values():
    for old,new in [('delta_ss','delta_l2'),('before_ss','step100_l2'),('after_ss','step200_l2')]:s[new]=math.sqrt(s.pop(old))
    s['changed_fraction']=s['changed_elements']/s['elements']
def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(8388608),b''):h.update(chunk)
    return h.hexdigest()
report=dict(method='Elementwise comparison of independently exported step100 and step200 adapters',
    files={v:dict(path=str(p),bytes=p.stat().st_size,sha256=digest(p)) for v,p in files.items()},
    configurations_identical=True,summary=dict(stats),effective_update_example=effective,tensors=rows)
(OUT/'tensor_comparison.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(dict(summary=dict(stats),effective_update_example=effective),indent=2))
