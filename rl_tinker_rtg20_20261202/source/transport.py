"""Snapshot of audited Tinker serialization, shifted token masks and clipped loss."""
import dataclasses
import json
import math
import time
import numpy as np
import tinker
import torch
from objective import ROOT, read, save
CONFIG=read(ROOT/'configuration.json')

def native(v):
    if dataclasses.is_dataclass(v): return {f.name:native(getattr(v,f.name)) for f in dataclasses.fields(v)}
    if hasattr(v,'model_dump'): return v.model_dump(mode='json')
    if isinstance(v,np.ndarray): return v.tolist()
    if isinstance(v,np.generic): return v.item()
    if isinstance(v,dict): return {k:native(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)): return [native(x) for x in v]
    return v


def event(kind, **details):
    value=dict(event=kind,time=time.time(),**details)
    with (ROOT/'events.jsonl').open('a') as f: f.write(json.dumps(value,allow_nan=False)+'\n')
    print(json.dumps(value,allow_nan=False),flush=True)


def make_datum(record,advantage):
    p,c=record['input_ids'],record['output_ids']; ids=p+c; offset=len(p)-1
    assert c and len(c)==len(record['sampling_logps'])
    return tinker.Datum(model_input=tinker.ModelInput.from_ints(ids[:-1]),loss_fn_inputs={
        'target_tokens':ids[1:],'weights':[0.]*offset+[1.]*len(c),
        'logprobs':[0.]*offset+record['sampling_logps'],
        'advantages':[0.]*offset+[advantage]*len(c)})


def loss_callback(path):
    def loss(data,logprobs):
        total=None;audits=[]
        for d,lp in zip(data,logprobs,strict=True):
            mask=d.loss_fn_inputs['weights'].to_torch().bool()
            new=lp[mask];old=d.loss_fn_inputs['logprobs'].to_torch()[mask]
            advantage=d.loss_fn_inputs['advantages'].to_torch()[mask]
            error=(new.detach()-old).abs()
            audits.append(dict(mean=float(error.mean()),max=float(error.max()),tokens=len(new)))
            ratio=(new-old).exp()
            term=-torch.minimum(ratio*advantage,ratio.clamp(.8,1.2)*advantage).sum()/CONFIG['loss_divisor']
            total=term if total is None else total+term
        passed=all(a['mean']<=.05 and a['max']<=1. for a in audits)
        save(path,dict(records=audits,pass_guard=passed))
        if not passed: raise RuntimeError('Behavior/training logprob mismatch; optimizer forbidden')
        assert total is not None and torch.isfinite(total)
        return total,dict(pilot_loss=float(total.detach()),max_mean_likelihood_error=max(a['mean'] for a in audits),
                          max_likelihood_error=max(a['max'] for a in audits),trained_tokens=sum(a['tokens'] for a in audits))
    return loss


