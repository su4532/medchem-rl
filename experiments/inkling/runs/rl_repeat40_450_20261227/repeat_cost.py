"""Sparse, per-completion PPO credit. Offsets are in original generated IDs."""
from dataclasses import dataclass
from array import array
import math

N=40
NEGATIVE_ELITES=.50
TOKEN_CAP=2048
RULE=dict(ngram=N,penalty_elites=NEGATIVE_ELITES,penalty_token_cap=TOKEN_CAP,
    scope='later copies in the same reasoning block; union of covered tokens',
    credit='min(0, applied) - 0.5 / elite_count * min(1, 2048 / marked_count)',
    visible='unchanged',prompt='zero')

@dataclass(frozen=True)
class Local:
    base:float
    repeat:float
    ranges:tuple
    def vector(self,length):
        values=[self.base]*length
        last=0
        for l,r in self.ranges:
            if not last<=l<r<=length:raise ValueError('Invalid repetition offsets')
            values[l:r]=[self.repeat]*(r-l)
            last=r
        return values

def spans(ids):
    # Match the frozen renderer and the existing reasoning counter.
    start=None
    for i,x in enumerate(ids):
        if x in (200001,200010,200006):
            if start is not None:yield start,i
            start=None
        elif x==200008 and i and ids[i-1]==200001:
            start=i+1
    if start is not None:yield start,len(ids)

def detect(ids):
    ranges=[]; tail=[]; count=0
    for lo,hi in spans(ids):
        block=ids[lo:hi]
        count+=len(block)
        tail=(tail+block[-1024:])[-1024:]
        if len(block)<N:continue
        a=array('I',block)
        blob=a.tobytes()
        width=a.itemsize
        first={}
        for j in range(hi-lo-N+1):
            key=blob[width*j:width*(j+N)]
            old=first.setdefault(key,j)
            if old==j:continue
            # With overlapping cycles, keep the original 40 tokens intact.
            l,r=lo+max(j,old+N),lo+j+N
            if ranges and l<=ranges[-1][1]:
                ranges[-1]=(ranges[-1][0],r)
            else:ranges.append((l,r))
    n=max(0,len(tail)-15)
    unique=len({tuple(tail[i:i+16]) for i in range(n)})
    return tuple(ranges),count,n-unique,n

def apply(scores,lanes,values,audit,weight):
    E=scores[0]['elite_count']
    assert E>=1 and all(s['elite_count']==E for s in scores)
    result=[]; detail=[]; marked=turns=positive=neutral=heavy=heavycut=thinking=0
    for lane,vs,rows in zip(lanes,values,audit,strict=True):
        out=[]; info=[]
        for r,w,row in zip(lane,vs,rows,strict=True):
            cuts,nt,dup,n=detect(r['output_ids'])
            assert nt==row['reasoning'] and w==row['applied'] and math.isfinite(w)
            num=sum(b-a for a,b in cuts)
            assert 0<=num<=nt
            isheavy=2*dup>n
            heavy+=isheavy
            heavycut+=int(isheavy and row['cutoff'])
            thinking+=nt
            normal=w*weight
            penalty=0.
            flag=None
            if num:
                turns+=1; marked+=num
                positive+=int(w>0); neutral+=int(w==0)
                penalty=NEGATIVE_ELITES/E*min(1.,TOKEN_CAP/num)
                flag=(min(0.,w)-penalty)*weight
                assert math.isfinite(flag) and flag<min(0.,normal)
                out.append(Local(normal,flag,cuts))
            else:out.append(normal)
            info.append(dict(turn=r['turn'],ranges=[list(pair) for pair in cuts],tokens=num,
                repeated16=dup,windows16=n,heavy=isheavy,base_weighted=normal,
                repeated_weighted=flag,extra_cost=penalty))
        result.append(out);detail.append(info)
    return result,detail,dict(repeat40_tokens=marked,repeat40_turns=turns,
        repeat40_original_positive=positive,repeat40_original_zero=neutral,
        heavy_repetition=heavy,heavy_cutoffs=heavycut,repeat40_fraction=marked/max(1,thinking))

def datum(native,record,value,divisor):
    if not isinstance(value,Local):
        return native.make_datum(record,value,divisor)
    import torch
    # Retain the original model input, targets, sampled logprobs and prompt mask.
    original=native.make_datum(record,value.base,divisor)
    vec=value.vector(len(record['output_ids']))
    scaled=torch.tensor(vec,dtype=torch.float32)/divisor
    if not torch.isfinite(scaled).all():raise ValueError('Nonfinite token credit')
    inputs=dict(original.loss_fn_inputs)
    inputs['advantages']=[0.]*(len(record['input_ids'])-1)+scaled.tolist()
    return native.tinker.Datum(model_input=original.model_input,loss_fn_inputs=inputs)
