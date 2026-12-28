"""Diagnostics for same-version and one-step PPO. No change to the PPO surrogate."""
from shared import *
import native, math, torch, repeat_cost
from collections import deque
OLD=ROOT.parent/'rl_async_450_20261226'
CAL=ROOT/'calibration'
RULE={'multiplier':2.,'kl_floor':.005,'kl_cap':.03,'outside_floor':.05,'outside_cap':.20,
      'same_mean_limit':.05,'same_max_limit':1.,'same_outside_limit':.05}
def check(cond,s):
    if not cond:raise ValueError(s)
def bind_input(x,request,seq):
    """Bind training IDs and behavior probabilities to original serialized requests and raw responses."""
    ids=[t for ch in request['prompt']['chunks'] for t in ch['tokens']]
    check(ids==x['input_ids'] and x['output_ids']==seq['tokens'] and x['sampling_logps']==seq['logprobs'],'Mismatched IDs or sampled logprobs')
    check(x['sampling_params']==request['sampling_params'] and x['behavior_version']==request['behavior_version'],'Wrong request version')
    cfg=x['sampling_params']
    check(cfg['max_tokens']==16384 and cfg['temperature']==cfg['top_p']==1. and cfg['top_k']==-1 and cfg['stop']==[200006],'Sampling parameter drift')
    check(len(ids)>0 and 0<len(seq['tokens'])==len(seq['logprobs'])<=16384 and all(math.isfinite(v) and v<=1e-6 for v in seq['logprobs']),'Invalid behavior log probabilities')
def evidence(d,records,version,seed):
    for j,x in enumerate(records):
        req=provider.read_trace(d/f'request-{j:03d}.json.gz')
        seq=provider.read_trace(d/f'raw-{j:03d}.json.gz')['sequences'][0]
        bind_input(x,req,seq)
        check(x['turn']==j and x['seed']==seed and x['behavior_version']==version and x['sampling_params']['seed']==provider.seed_for(seed,j)%(2**31-1),'Wrong seed or turn')
        check(x['messages']==req['messages'] and x['stop_reason']==seq['stop_reason'],'Wrong message or stop reason')
def measure(records,result):
    check(len(records)==len(result.loss_fn_outputs),'Wrong number of model outputs')
    audits=[]
    for (rec,adv),output in zip(records,result.loss_fn_outputs,strict=True):
        vec=output['logprobs'].to_torch().detach().double().flatten()
        start=len(rec['input_ids'])-1
        old=torch.tensor(rec['sampling_logps'],dtype=torch.float64)
        check(start>=0 and len(vec)==start+len(old) and len(old)==len(rec['output_ids'])>0,'Bad logprob shape')
        lp=vec[start:]
        check(torch.isfinite(vec).all() and torch.isfinite(old).all() and lp.max()<=1e-6 and old.max()<=1e-6,'Invalid logprobs')
        delta=lp-old
        ratio=delta.exp()
        check(torch.isfinite(ratio).all() and ratio.min()>0,'Invalid importance ratio')
        outside=(ratio<.8)|(ratio>1.2)
        if isinstance(adv,repeat_cost.Local):
            val=torch.tensor(adv.vector(len(old)),dtype=torch.float32)
            limited=((val>0)&(ratio>1.2))|((val<0)&(ratio<.8))
        else:
            limited=(ratio>1.2) if adv>0 else (ratio<.8) if adv<0 else torch.zeros_like(outside)
        a=dict(tokens=len(old),mean=float(delta.abs().mean()),max=float(delta.abs().max()),
            kl=float((torch.expm1(delta)-delta).mean()),sample_log_gap=float(-delta.mean()),
            completion_mean_ratio=float(ratio.mean()),completion_clipped_fraction=float(outside.double().mean()),
            outside=int(outside.sum()),surrogate_clipped=int(limited.sum()),label=rec.get('probe','batch'))
        check(all(math.isfinite(v) for v in a.values() if isinstance(v,float)), 'Nonfinite drift')
        audits.append(a)
    return audits
def aggregate(a):
    n=sum(x['tokens'] for x in a)
    check(n>0,'Empty audit')
    def avg(k):return math.fsum(x['tokens']*x[k] for x in a)/n
    return dict(active_tokens=n,records=len(a),kl=avg('kl'),sample_log_gap=avg('sample_log_gap'),
        mean_abs_delta=avg('mean'),max_abs_delta=max(x['max'] for x in a),mean_ratio=avg('completion_mean_ratio'),
        clipped_frac=sum(x['outside'] for x in a)/n,surrogate_clipped_frac=sum(x['surrogate_clipped'] for x in a)/n)
def limits(rows):
    # Predefined before live calibration. Whole group DGAT2 and each of eight distinct prompt strata.
    def bound(field,prefix):
        hi=max(x[field] for x in rows)
        return min(RULE[prefix+'_cap'],max(RULE[prefix+'_floor'],RULE['multiplier']*hi))
    return dict(kl=bound('kl','kl'),clipped_frac=bound('clipped_frac','outside'))
def guard(lag,details,bounds=None):
    if lag not in (0,1): raise native.PolicyVersionMismatch('Lag outside permitted set')
    a=details['audits'];diag=aggregate(a)
    if not all(math.isfinite(z) for z in [*diag.values(),details['loss_sum']]):
        raise native.LikelihoodMismatch('Nonfinite batch',a)
    if lag==0:
        if any(x['mean']>RULE['same_mean_limit'] or x['max']>RULE['same_max_limit'] for x in a) or diag['clipped_frac']>RULE['same_outside_limit']:
            raise native.LikelihoodMismatch('Same-policy likelihood mismatch',a)
    else:
        check(0<bounds['kl']<=RULE['kl_cap'] and 0<bounds['clipped_frac']<=RULE['outside_cap'],'Invalid drift limits')
        if diag['kl']>bounds['kl'] or diag['clipped_frac']>bounds['clipped_frac']:
            raise native.LikelihoodMismatch('One-step drift limit exceeded',a)
    return diag
async def execute(b,chunks,backward):
    cfg=b.config
    assert cfg['loss_divisor']==16384 and cfg['clip']==.2 and native.CLIPPING==dict(clip_low_threshold=.8,clip_high_threshold=1.2)
    fn=b.training.forward_backward if backward else b.training.forward
    pending=deque();audits=[];timings=[];metrics=[];i=0
    try:
        while pending or i<len(chunks):
            while len(pending)<4 and i<len(chunks):
                b.meter.check()
                data=[repeat_cost.datum(native,r,v,cfg['loss_divisor']) for r,v in chunks[i]]
                now=time.monotonic();pending.append((i,fn(data,'ppo',native.CLIPPING),now));i+=1
            idx,request,began=pending.popleft()
            response=await b.meter.wait(request)
            audits.extend(measure(chunks[idx],response))
            metrics.append(response.metrics)
            timings.append(dict(chunk=idx,seconds=time.monotonic()-began))
    except BaseException:
        await asyncio.gather(*(b.meter.wait(x[1]) for x in pending),return_exceptions=True)
        raise
    return dict(audits=audits,timings=timings,chunk_metrics=metrics,loss_sum=sum(x['loss:sum'] for x in metrics),
                pipeline_depth=4,backward=backward)
def chunks(b,lanes,vals):
    return native.split_records(lanes,vals,b.config['backward_token_budget'],b.config['backward_max_records'])
async def step(b):
    c=b.config
    b.meter.check()
    r=await b.meter.wait(b.training.optim_step(tinker.AdamParams(learning_rate=c['learning_rate'],beta1=c['adam_beta1'],
           beta2=c['adam_beta2'],eps=c['adam_eps'],weight_decay=c['weight_decay'],grad_clip_norm=c['grad_clip_norm'])))
    norm=r.metrics['unclipped_grad_l2:mean']
    check(math.isfinite(norm) and norm>0,'Optimizer norm invalid')
    return r
async def close(b,ok,folder):
    if b.service is not None:
        try:await asyncio.wait_for(b.service.close('success' if ok else 'errored'),timeout=120)
        except Exception as exc:
            event(folder,'close_error',error=type(exc).__name__)
            if ok:raise
