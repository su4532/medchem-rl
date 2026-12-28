"""Candidate native-PPO transport for fixed-divisor GRPO-style advantages.

No reward/baseline logic lives here. Preserve immutable prompt/completion IDs,
scale only completion advantages, accumulate chunk gradients in submission order,
and authorize an optimizer step only after every returned likelihood guard passes.
"""
import asyncio
from collections import deque
from dataclasses import dataclass
import inspect
import math
import time

import tinker
import torch

CLIPPING={'clip_low_threshold':.8,'clip_high_threshold':1.2}


class LikelihoodMismatch(RuntimeError):
    def __init__(self,message,audits):
        super().__init__(message);self.audits=audits;self.restored=False


class PolicyVersionMismatch(ValueError):
    pass


def make_datum(record,advantage,loss_divisor):
    p,c=record['input_ids'],record['output_ids']
    if not p or not c or len(c)!=len(record['sampling_logps']):raise ValueError('Incomplete token/logprob record')
    if not math.isfinite(advantage) or not math.isfinite(loss_divisor) or loss_divisor<=0:raise ValueError('Invalid advantage/divisor')
    if any(not math.isfinite(x) for x in record['sampling_logps']):raise ValueError('Nonfinite sampling logprob')
    offset=len(p)-1;ids=p+c
    # Match the callback's float32 advantage before applying its fixed divisor.
    scaled=float(torch.tensor(advantage,dtype=torch.float32)/loss_divisor)
    return tinker.Datum(model_input=tinker.ModelInput.from_ints(ids[:-1]),loss_fn_inputs={
        'target_tokens':ids[1:],
        'logprobs':[0.]*offset+record['sampling_logps'],
        'advantages':[0.]*offset+[scaled]*len(c),
    })


def split_records(episodes,advantages,token_budget,max_records):
    active=[(r,a) for lane,values in zip(episodes,advantages,strict=True) for r,a in zip(lane,values,strict=True) if a!=0]
    if not active:raise ValueError('No nonzero per-turn advantages')
    chunks=[];chunk=[];tokens=0
    for record,advantage in active:
        n=len(record['input_ids'])+len(record['output_ids'])-1
        if chunk and (tokens+n>token_budget or len(chunk)>=max_records):chunks.append(chunk);chunk=[];tokens=0
        chunk.append((record,advantage));tokens+=n
    if chunk:chunks.append(chunk)
    return chunks


def audit_result(records,result,mean_limit=.05,max_limit=1.):
    if len(records)!=len(result.loss_fn_outputs):raise LikelihoodMismatch('Training result count mismatch',[])
    audits=[]
    for (record,_),output in zip(records,result.loss_fn_outputs,strict=True):
        values=output['logprobs'].to_torch().detach().float().flatten()
        expected=len(record['input_ids'])+len(record['output_ids'])-1
        if len(values)!=expected or not torch.isfinite(values).all():
            raise LikelihoodMismatch('Returned training logprobs have invalid shape or values',audits)
        current=values[len(record['input_ids'])-1:]
        old=torch.tensor(record['sampling_logps'],dtype=torch.float32)
        error=(current-old).abs();ratio=(current-old).exp()
        audits.append(dict(mean=float(error.mean()),max=float(error.max()),tokens=len(current),
                           completion_mean_ratio=float(ratio.mean()),
                           completion_clipped_fraction=float(((ratio<.8)|(ratio>1.2)).float().mean())))
    if any(a['mean']>mean_limit or a['max']>max_limit for a in audits):
        raise LikelihoodMismatch('Post-backward likelihood guard failed; optimizer step forbidden',audits)
    return audits


async def direct_await(value):return await value


async def backward(client,chunks,loss_divisor,pipeline_depth=1,await_call=direct_await,on_result=None):
    """Queue bounded gradient requests; never queue optimizer work here."""
    if pipeline_depth<1:raise ValueError('Pipeline depth must be positive')
    pending=deque();next_chunk=0;all_audits=[];metrics=[];timings=[]
    def fill():
        nonlocal next_chunk
        while len(pending)<pipeline_depth and next_chunk<len(chunks):
            index=next_chunk;data=[make_datum(r,a,loss_divisor) for r,a in chunks[index]]
            started=time.perf_counter();future=client.forward_backward(data,'ppo',CLIPPING)
            pending.append((index,future,started));next_chunk+=1
    fill()
    try:
        while pending:
            index,future,started=pending.popleft();result=await await_call(future)
            audits=audit_result(chunks[index],result);all_audits.extend(audits);metrics.append(result.metrics)
            timings.append(dict(chunk=index,submitted_to_received_seconds=time.perf_counter()-started))
            if on_result:
                value=on_result(index,result,audits)
                if inspect.isawaitable(value):await value
            fill()
    except LikelihoodMismatch:
        # Later queued requests may already have accumulated gradients. Drain
        # them before the caller retires this client and restores the checkpoint.
        await asyncio.gather(*(await_call(future) for _,future,_ in pending),return_exceptions=True)
        raise
    return dict(audits=all_audits,chunk_metrics=metrics,timings=timings,
                loss_sum=sum(x['loss:sum'] for x in metrics),pipeline_depth=pipeline_depth,
                diagnostic_scope='Server PPO diagnostics include prompt positions; local audits use completion tokens only.')


async def guarded_update(client,chunks,config,checkpoint,restore_checkpoint,pipeline_depth=1,
                         await_call=direct_await,on_result=None):
    versions={record.get('behavior_version') for chunk in chunks for record,_ in chunk}
    if versions!={checkpoint}:
        raise PolicyVersionMismatch('Strict on-policy update requires every behavior version to match the committed learner checkpoint')
    try:
        summary=await backward(client,chunks,config['loss_divisor'],pipeline_depth,await_call,on_result)
    except LikelihoodMismatch as exc:
        # Recreating from weights AND optimizer discards every accumulated
        # gradient. An invalid client must never be used for another update.
        await restore_checkpoint(checkpoint)
        exc.restored=True
        raise
    c=config
    result=await await_call(client.optim_step(tinker.AdamParams(learning_rate=c['learning_rate'],
        beta1=c['adam_beta1'],beta2=c['adam_beta2'],eps=c['adam_eps'],weight_decay=c['weight_decay'],grad_clip_norm=c['grad_clip_norm'])))
    norm=result.metrics['unclipped_grad_l2:mean']
    if not math.isfinite(norm) or norm<=0:raise RuntimeError('Mixed-reward update has no finite positive gradient')
    return summary,result
