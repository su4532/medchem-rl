"""Descriptive within/between transport variation; no provider/model calls."""
import hashlib
import itertools
import json
import math
from pathlib import Path

import torch
from safetensors import safe_open

ROOT=Path(__file__).resolve().parent
BENCH=ROOT.parent/'tinker_optimizations_20261206'


def main():
    torch.set_num_threads(2)
    paths={
        'callback_1':BENCH/'numerical/real/callback/adapter/adapter_model.safetensors',
        'callback_2':BENCH/'reproducibility/numerical/real/callback/adapter/adapter_model.safetensors',
        'native_1':BENCH/'numerical/real/native_serial/adapter/adapter_model.safetensors',
        'native_2':BENCH/'reproducibility/numerical/real/native_serial/adapter/adapter_model.safetensors',
        'pipeline_1':BENCH/'numerical/real/native_pipelined/adapter/adapter_model.safetensors'}
    paths['initial']=BENCH/'initial-adapter/adapter_model.safetensors'
    inputs={}
    for name,path in paths.items():
        wanted=json.loads((path.parent/'files.json').read_text())[path.name]['sha256']
        digest=hashlib.sha256()
        with path.open('rb') as handle:
            for block in iter(lambda:handle.read(1024*1024),b''):digest.update(block)
        assert digest.hexdigest()==wanted,path
        inputs[name]=dict(path=str(path),sha256=wanted)
    norms={k:0. for k in paths if k!='initial'}
    pairs={pair:dict(squared_distance=0.,dot=0.) for pair in itertools.combinations(norms,2)}
    mean_distance2=0.;parameters=0
    handles={key:safe_open(str(path),framework='pt',device='cpu') for key,path in paths.items()}
    try:
        keys=set(handles['initial'].keys())
        assert all(set(handle.keys())==keys for handle in handles.values())
        for key in sorted(keys):
            initial=handles['initial'].get_tensor(key).double()
            updates={name:handles[name].get_tensor(key).double()-initial for name in norms}
            parameters+=initial.numel()
            for name,value in updates.items():norms[name]+=float(value.square().sum())
            for (a,b),row in pairs.items():
                row['squared_distance']+=float((updates[a]-updates[b]).square().sum())
                row['dot']+=float((updates[a]*updates[b]).sum())
            delta=(updates['callback_1']+updates['callback_2']-updates['native_1']-updates['native_2'])/2
            mean_distance2+=float(delta.square().sum())
    finally:
        for handle in handles.values():handle.__exit__(None,None,None)
    scale2=sum(norms[x] for x in ['callback_1','callback_2','native_1','native_2'])/4
    output=[]
    for (a,b),row in pairs.items():
        output.append(dict(a=a,b=b,distance_relative_to_common_rms_update=math.sqrt(row['squared_distance']/scale2),
                           cosine=row['dot']/math.sqrt(norms[a]*norms[b]),squared_distance=row['squared_distance']))
    control_variance=pairs['callback_1','callback_2']['squared_distance']/2
    native_variance=pairs['native_1','native_2']['squared_distance']/2
    bias_corrected=mean_distance2-control_variance/2-native_variance/2
    result=dict(parameters=parameters,input_adapters=inputs,paired_distances=output,
                common_rms_update_l2=math.sqrt(scale2),centroid_distance_relative_to_rms=math.sqrt(mean_distance2/scale2),
                estimated_noise_contribution_to_squared_centroid_distance=(control_variance+native_variance)/2,
                observed_squared_centroid_distance=mean_distance2,
                unbiased_estimate_squared_mean_shift=bias_corrected,
                interpretation='Exploratory only. Two independent runs per callback/native arm give an unstable noise estimate, and one pipeline run cannot estimate pipeline repeatability. Parameter coordinates are not independent experimental replicates. This is not an equivalence decision and does not resolve the full 74-chunk result.',
                live_tinker_calls=0)
    (ROOT/'saved-analysis.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
